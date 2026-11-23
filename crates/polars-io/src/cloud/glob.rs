use std::borrow::Cow;

use futures::TryStreamExt;
use object_store::path::Path;
use polars_error::{PolarsResult, polars_bail, polars_err};
use polars_utils::pl_path::{CloudScheme, PlPath, PlRefPath};
use polars_utils::pl_str::PlSmallStr;
use regex::Regex;

use super::{CloudOptions, ObjectStoreLocation};

/// Converts a glob to regex form.
///
/// # Returns
/// 1. the prefix part (all path components until the first one with '*')
/// 2. a regular expression representation of the rest.
pub(crate) fn extract_prefix_expansion(path: &str) -> PolarsResult<(Cow<'_, str>, Option<String>)> {
    // (offset, len, replacement)
    let mut replacements: Vec<(usize, usize, &[u8])> = vec![];

    // The position after the last slash before glob characters begin.
    // `a/b/c*/`
    //      ^
    let mut pos: usize = if let Some(after_last_slash) =
        memchr::memchr2(b'*', b'[', path.as_bytes()).map(|i| {
            path.as_bytes()[..i]
                .iter()
                .rposition(|x| *x == b'/')
                .map_or(0, |x| 1 + x)
        }) {
        // First value is used as the starting point later.
        replacements.push((after_last_slash, 0, &[]));
        after_last_slash
    } else {
        usize::MAX
    };

    while pos < path.len() {
        match memchr::memchr2(b'*', b'.', &path.as_bytes()[pos..]) {
            None => break,
            Some(i) => pos += i,
        }

        let (len, replace): (usize, &[u8]) = match &path[pos..] {
            // Accept:
            // - `**/`
            // - `**` only if it is the end of the path
            v if v.starts_with("**") && (v.len() == 2 || v.as_bytes()[2] == b'/') => {
                // Wrapping in a capture group ensures we also match non-nested paths.
                (3, b"(.*/)?" as _)
            },
            v if v.starts_with("**") => {
                polars_bail!(ComputeError: "invalid ** glob pattern")
            },
            v if v.starts_with('*') => (1, b"[^/]*" as _),
            // Dots need to be escaped in regex.
            v if v.starts_with('.') => (1, b"\\." as _),
            _ => {
                pos += 1;
                continue;
            },
        };

        replacements.push((pos, len, replace));
        pos += len;
    }

    if replacements.is_empty() {
        return Ok((Cow::Borrowed(path), None));
    }

    let prefix = Cow::Borrowed(&path[..replacements[0].0]);

    let mut pos = replacements[0].0;
    let mut expansion = Vec::with_capacity(path.len() - pos);
    expansion.push(b'^');

    for (offset, len, replace) in replacements {
        expansion.extend_from_slice(&path.as_bytes()[pos..offset]);
        expansion.extend_from_slice(replace);
        pos = offset + len;
    }

    if pos < path.len() {
        expansion.extend_from_slice(&path.as_bytes()[pos..]);
    }

    expansion.push(b'$');

    Ok((prefix, Some(String::from_utf8(expansion).unwrap())))
}

/// A location on cloud storage, may have wildcards.
#[derive(PartialEq, Debug, Default)]
pub struct CloudLocation {
    /// The scheme (s3, ...).
    pub scheme: &'static str,
    /// The bucket name.
    pub bucket: PlSmallStr,
    /// The prefix inside the bucket, this will be the full key when wildcards are not used.
    pub prefix: String,
    /// The path components that need to be expanded.
    pub expansion: Option<PlSmallStr>,
    /// The version of the object, if the URL selects one.
    pub version: Option<PlSmallStr>,
}

/// Splits the object version off a cloud URL (or key). Returns the URL without the version, and
/// the version. The syntax depends on the cloud:
/// * AWS S3: `s3://bucket/key?versionId=<version>`
/// * Azure: `az://container/key?versionid=<version>`
/// * Google Cloud Storage: `gs://bucket/key#<generation>`
///
/// The `versionId` key is not case sensitive. Other URLs are returned unchanged.
pub fn split_object_version(scheme: Option<CloudScheme>, url: &str) -> (&str, Option<&str>) {
    let split = match scheme {
        Some(
            CloudScheme::S3
            | CloudScheme::S3a
            | CloudScheme::Abfs
            | CloudScheme::Abfss
            | CloudScheme::Adl
            | CloudScheme::Az
            | CloudScheme::Azure,
        ) => url.rsplit_once('?').and_then(|(url, query)| {
            let (key, version) = query.split_once('=')?;
            (key.eq_ignore_ascii_case("versionId")
                && !version.is_empty()
                && !version.contains(['&', '/', '?', '#']))
            .then_some((url, version))
        }),
        Some(CloudScheme::Gs | CloudScheme::Gcs) => {
            url.rsplit_once('#').filter(|(_, generation)| {
                !generation.is_empty() && generation.bytes().all(|b| b.is_ascii_digit())
            })
        },
        _ => None,
    };

    match split {
        Some((url, version)) => (url, Some(version)),
        None => (url, None),
    }
}

/// Splits an HTTP(S) URL into `scheme://authority` and the object path after it, if the object
/// path round-trips through [`Path`] unchanged. Otherwise the URL gets its own store.
pub(crate) fn split_http_url(path: &PlPath) -> Option<(&str, &str)> {
    let (base_url, rest) = path.as_str().split_at(path.authority_end_position());
    // `authority_end_position` only stops at '/'.
    if base_url.contains(['?', '#', '\\']) {
        return None;
    }
    let object_path = rest.strip_prefix('/').unwrap_or(rest);
    Path::parse(object_path)
        .is_ok_and(|p| p.as_ref() == object_path)
        .then_some((base_url, object_path))
}

impl CloudLocation {
    /// The object at this location. Only valid without an expansion.
    pub fn object_store_location(&self) -> PolarsResult<ObjectStoreLocation> {
        Ok(ObjectStoreLocation::new(
            super::object_path_from_str(&self.prefix)?,
            self.version.clone(),
        ))
    }

    pub fn new(path: PlRefPath, glob: bool) -> PolarsResult<Self> {
        if let Some(scheme @ CloudScheme::Http | scheme @ CloudScheme::Https) = path.scheme() {
            // Http/s does not glob; the prefix is empty if the store is tied to the URL.
            return Ok(CloudLocation {
                scheme: scheme.as_str(),
                prefix: split_http_url(&path).map_or_else(String::new, |(_, p)| p.to_string()),
                ..Default::default()
            });
        }

        let path_is_local = matches!(
            path.scheme(),
            None | Some(CloudScheme::File | CloudScheme::FileNoHostname)
        );

        let (bucket, key) = path
            .strip_scheme_split_authority()
            .ok_or(Cow::Borrowed(
                "could not extract bucket/key (path did not contain '/')",
            ))
            .and_then(|x @ (bucket, _)| {
                let bucket_is_empty = bucket.is_empty();

                if path_is_local && !bucket_is_empty {
                    Err(Cow::Owned(format!(
                        "unsupported: non-empty hostname for 'file:' URI: '{bucket}'",
                    )))
                } else if bucket_is_empty && !path_is_local {
                    Err(Cow::Borrowed("empty bucket name"))
                } else {
                    Ok(x)
                }
            })
            .map_err(|failed_reason| {
                polars_err!(
                    ComputeError:
                    "failed to create CloudLocation: {} (path: '{}')",
                    failed_reason,
                    path,
                )
            })?;

        let key = if path_is_local {
            key
        } else {
            key.strip_prefix('/').unwrap_or(key)
        };

        let (key, version) = split_object_version(path.scheme(), key);

        let (prefix, expansion) = if glob {
            let (prefix, expansion) = extract_prefix_expansion(key)?;

            assert_eq!(prefix.starts_with('/'), key.starts_with('/'));

            (prefix, expansion.map(|x| x.into()))
        } else {
            (key.into(), None)
        };

        if version.is_some() && (expansion.is_some() || key.is_empty() || key.ends_with('/')) {
            polars_bail!(
                ComputeError:
                "an object version can only be given for a single object, not for a glob or \
                directory (path: '{}')",
                path,
            )
        }

        Ok(CloudLocation {
            scheme: path.scheme().unwrap_or(CloudScheme::File).as_str(),
            bucket: PlSmallStr::from_str(bucket),
            prefix: prefix.into_owned(),
            expansion,
            version: version.map(PlSmallStr::from_str),
        })
    }
}

/// Return a full url from a key relative to the given location.
fn full_url(scheme: &str, bucket: &str, key: Path) -> String {
    format!("{scheme}://{bucket}/{key}")
}

/// A simple matcher, if more is required consider depending on https://crates.io/crates/globset.
/// The Cloud list api returns a list of all the file names under a prefix, there is no additional cost of `readdir`.
pub(crate) struct Matcher {
    prefix: String,
    re: Option<Regex>,
}

impl Matcher {
    /// Build a Matcher for the given prefix and expansion.
    pub(crate) fn new(prefix: String, expansion: Option<&str>) -> PolarsResult<Matcher> {
        // Cloud APIs accept a prefix without any expansion, extract it.
        let re = expansion
            .map(polars_utils::regex_cache::compile_regex)
            .transpose()?;
        Ok(Matcher { prefix, re })
    }

    pub(crate) fn is_matching(&self, key: &str) -> bool {
        if !key.starts_with(self.prefix.as_str()) {
            // Prefix does not match, should not happen.
            return false;
        }
        if self.re.is_none() {
            return true;
        }
        let last = &key[self.prefix.len()..];
        self.re.as_ref().unwrap().is_match(last.as_ref())
    }
}

/// List files with a prefix derived from the pattern.
pub async fn glob(
    url: PlRefPath,
    cloud_options: Option<&CloudOptions>,
) -> PolarsResult<Vec<(String, u64)>> {
    // Find the fixed prefix, up to the first '*'.

    let (
        CloudLocation {
            scheme,
            bucket,
            prefix,
            expansion,
            version: _,
        },
        store,
    ) = super::build_object_store(url, cloud_options, true).await?;
    let matcher = &Matcher::new(
        if scheme == "file" {
            // For local paths the returned location has the leading slash stripped.
            prefix[1..].into()
        } else {
            prefix.clone()
        },
        expansion.as_deref(),
    )?;

    let path = Path::from(prefix.as_str());
    let path = Some(&path);

    let mut locations = store
        .exec_with_rebuild_retry_on_err(|store| async move {
            store
                .list(path)
                .try_filter_map(|x| async move {
                    // Keep the LIST-reported byte size alongside the path.
                    let out = (x.size > 0 && matcher.is_matching(x.location.as_ref()))
                        .then_some((x.location, x.size));
                    Ok(out)
                })
                .try_collect::<Vec<_>>()
                .await
        })
        .await?;

    locations.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    Ok(locations
        .into_iter()
        .map(|(l, size)| (full_url(scheme, &bucket, l), size))
        .collect::<Vec<_>>())
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn test_cloud_location() {
        assert_eq!(
            CloudLocation::new(PlRefPath::new("s3://a/b"), true).unwrap(),
            CloudLocation {
                scheme: "s3",
                bucket: "a".into(),
                prefix: "b".into(),
                expansion: None,
                version: None,
            }
        );
        assert_eq!(
            CloudLocation::new(PlRefPath::new("s3://a/b/*.c"), true).unwrap(),
            CloudLocation {
                scheme: "s3",
                bucket: "a".into(),
                prefix: "b/".into(),
                expansion: Some("^[^/]*\\.c$".into()),
                version: None,
            }
        );
        assert_eq!(
            CloudLocation::new(PlRefPath::new("file:///a/b"), true).unwrap(),
            CloudLocation {
                scheme: "file",
                bucket: "".into(),
                prefix: "/a/b".into(),
                expansion: None,
                version: None,
            }
        );
        assert_eq!(
            CloudLocation::new(PlRefPath::new("file:/a/b"), true).unwrap(),
            CloudLocation {
                scheme: "file",
                bucket: "".into(),
                prefix: "/a/b".into(),
                expansion: None,
                version: None,
            }
        );
    }

    #[test]
    fn test_extract_prefix_expansion() {
        assert!(extract_prefix_expansion("**url").is_err());
        assert_eq!(
            extract_prefix_expansion("a/b.c").unwrap(),
            ("a/b.c".into(), None)
        );
        assert_eq!(
            extract_prefix_expansion("a/**").unwrap(),
            ("a/".into(), Some("^(.*/)?$".into()))
        );
        assert_eq!(
            extract_prefix_expansion("a/**/b").unwrap(),
            ("a/".into(), Some("^(.*/)?b$".into()))
        );
        assert_eq!(
            extract_prefix_expansion("a/**/*b").unwrap(),
            ("a/".into(), Some("^(.*/)?[^/]*b$".into()))
        );
        assert_eq!(
            extract_prefix_expansion("a/**/data/*b").unwrap(),
            ("a/".into(), Some("^(.*/)?data/[^/]*b$".into()))
        );
        assert_eq!(
            extract_prefix_expansion("a/*b").unwrap(),
            ("a/".into(), Some("^[^/]*b$".into()))
        );
    }

    #[test]
    fn test_matcher_file_name() {
        let cloud_location =
            CloudLocation::new(PlRefPath::new("s3://bucket/folder/*.parquet"), true).unwrap();
        let a = Matcher::new(cloud_location.prefix, cloud_location.expansion.as_deref()).unwrap();
        // Regular match.
        assert!(a.is_matching(Path::from("folder/1.parquet").as_ref()));
        // Require . in the file name.
        assert!(!a.is_matching(Path::from("folder/1parquet").as_ref()));
        // Intermediary folders are not allowed.
        assert!(!a.is_matching(Path::from("folder/other/1.parquet").as_ref()));
    }

    #[test]
    fn test_matcher_folders() {
        let cloud_location =
            CloudLocation::new(PlRefPath::new("s3://bucket/folder/**/*.parquet"), true).unwrap();

        let a = Matcher::new(cloud_location.prefix, cloud_location.expansion.as_deref()).unwrap();
        // Intermediary folders are optional.
        assert!(a.is_matching(Path::from("folder/1.parquet").as_ref()));
        // Intermediary folders are allowed.
        assert!(a.is_matching(Path::from("folder/other/1.parquet").as_ref()));

        let cloud_location =
            CloudLocation::new(PlRefPath::new("s3://bucket/folder/**/data/*.parquet"), true)
                .unwrap();
        let a = Matcher::new(cloud_location.prefix, cloud_location.expansion.as_deref()).unwrap();

        // Required folder `data` is missing.
        assert!(!a.is_matching(Path::from("folder/1.parquet").as_ref()));
        // Required folder is present.
        assert!(a.is_matching(Path::from("folder/data/1.parquet").as_ref()));
        // Required folder is present and additional folders are allowed.
        assert!(a.is_matching(Path::from("folder/other/data/1.parquet").as_ref()));
    }

    #[test]
    fn test_split_object_version() {
        fn split(url: &str) -> (&str, Option<&str>) {
            split_object_version(PlRefPath::new(url).scheme(), url)
        }

        assert_eq!(split("s3://a/b?versionId=v1"), ("s3://a/b", Some("v1")));
        assert_eq!(split("s3a://a/b?versionid=v1"), ("s3a://a/b", Some("v1")));
        assert_eq!(split("az://a/b?versionid=v1"), ("az://a/b", Some("v1")));
        assert_eq!(
            split("abfss://c@a.dfs.core.windows.net/b?versionid=2025-01-01T00:00:00.0000000Z"),
            (
                "abfss://c@a.dfs.core.windows.net/b",
                Some("2025-01-01T00:00:00.0000000Z")
            )
        );
        assert_eq!(split("gs://a/b#123"), ("gs://a/b", Some("123")));
        assert_eq!(split("gcs://a/b#123"), ("gcs://a/b", Some("123")));

        // Not a version.
        assert_eq!(split("s3://a/b"), ("s3://a/b", None));
        assert_eq!(split("s3://a/b?"), ("s3://a/b?", None));
        assert_eq!(split("s3://a/b?versionId="), ("s3://a/b?versionId=", None));
        assert_eq!(split("s3://a/b?other=v1"), ("s3://a/b?other=v1", None));
        assert_eq!(
            split("s3://a/b?versionId=v1&other=1"),
            ("s3://a/b?versionId=v1&other=1", None)
        );
        assert_eq!(split("s3://a/b?/c"), ("s3://a/b?/c", None));
        assert_eq!(split("s3://a/b#123"), ("s3://a/b#123", None));
        assert_eq!(split("gs://a/b#"), ("gs://a/b#", None));
        assert_eq!(split("gs://a/b#v1"), ("gs://a/b#v1", None));
        assert_eq!(
            split("gs://a/b?versionId=v1"),
            ("gs://a/b?versionId=v1", None)
        );
        assert_eq!(split("file:///a/b#123"), ("file:///a/b#123", None));
        assert_eq!(split("/a/b?versionId=v1"), ("/a/b?versionId=v1", None));
        assert_eq!(
            split("https://a.com/b?versionId=v1"),
            ("https://a.com/b?versionId=v1", None)
        );
    }

    #[test]
    fn test_cloud_location_version() {
        for glob in [false, true] {
            assert_eq!(
                CloudLocation::new(PlRefPath::new("s3://a/b/c.parquet?versionId=v1"), glob)
                    .unwrap(),
                CloudLocation {
                    scheme: "s3",
                    bucket: "a".into(),
                    prefix: "b/c.parquet".into(),
                    expansion: None,
                    version: Some("v1".into()),
                }
            );
            assert_eq!(
                CloudLocation::new(PlRefPath::new("gs://a/b/c.parquet#123"), glob).unwrap(),
                CloudLocation {
                    scheme: "gs",
                    bucket: "a".into(),
                    prefix: "b/c.parquet".into(),
                    expansion: None,
                    version: Some("123".into()),
                }
            );

            // A version needs a single object.
            assert!(CloudLocation::new(PlRefPath::new("s3://a/b/?versionId=v1"), glob).is_err());
            assert!(CloudLocation::new(PlRefPath::new("s3://a?versionId=v1"), glob).is_err());
        }

        assert!(CloudLocation::new(PlRefPath::new("s3://a/*.parquet?versionId=v1"), true).is_err());
    }

    #[test]
    fn test_cloud_location_no_glob() {
        let cloud_location = CloudLocation::new(PlRefPath::new("s3://bucket/[*"), false).unwrap();
        assert_eq!(
            cloud_location,
            CloudLocation {
                scheme: "s3",
                bucket: "bucket".into(),
                prefix: "[*".into(),
                expansion: None,
                version: None,
            },
        )
    }

    #[test]
    fn test_cloud_location_percentages() {
        use super::CloudLocation;

        let path = "s3://bucket/%25";
        let cloud_location = CloudLocation::new(PlRefPath::new(path), true).unwrap();

        assert_eq!(
            cloud_location,
            CloudLocation {
                scheme: "s3",
                bucket: "bucket".into(),
                prefix: "%25".into(),
                expansion: None,
                version: None,
            }
        );

        let path = "https://pola.rs/%25";
        let cloud_location = CloudLocation::new(PlRefPath::new(path), true).unwrap();

        assert_eq!(
            cloud_location,
            CloudLocation {
                scheme: "https",
                bucket: "".into(),
                prefix: "%25".into(),
                expansion: None,
                version: None,
            }
        );
    }

    #[test]
    fn test_split_http_url() {
        use super::split_http_url;

        let check = |url: &str, expected: Option<(&str, &str)>| {
            assert_eq!(split_http_url(&PlRefPath::new(url)), expected, "{url}")
        };

        check(
            "https://pola.rs/a/b.parquet",
            Some(("https://pola.rs", "a/b.parquet")),
        );
        check(
            "http://u:pw@10.0.0.1:9000/b/k.ipc?X-Amz-Signature=a%2Fb#f",
            Some((
                "http://u:pw@10.0.0.1:9000",
                "b/k.ipc?X-Amz-Signature=a%2Fb#f",
            )),
        );
        check("https://pola.rs/%25", Some(("https://pola.rs", "%25")));
        check("https://pola.rs/", Some(("https://pola.rs", "")));
        check("https://pola.rs", Some(("https://pola.rs", "")));

        // Not preserved by `Path`, or authority not terminated by '/'.
        check("https://pola.rs/dir/", None);
        check("https://pola.rs//a", None);
        check("https://pola.rs/a//b", None);
        check("https://pola.rs/a/../b", None);
        check("https://pola.rs?a=/b", None);
        check("https://pola.rs\\a/b", None);
    }

    #[test]
    fn test_glob_wildcard_21736() {
        let path = "s3://bucket/folder/**/data.parquet";
        let cloud_location = CloudLocation::new(PlRefPath::new(path), true).unwrap();

        let a = Matcher::new(cloud_location.prefix, cloud_location.expansion.as_deref()).unwrap();

        assert!(!a.is_matching("folder/_data.parquet"));

        assert!(a.is_matching("folder/data.parquet"));
        assert!(a.is_matching("folder/abc/data.parquet"));
        assert!(a.is_matching("folder/abc/def/data.parquet"));

        let path = "s3://bucket/folder/data_*.parquet";
        let cloud_location = CloudLocation::new(PlRefPath::new(path), true).unwrap();

        let a = Matcher::new(cloud_location.prefix, cloud_location.expansion.as_deref()).unwrap();

        assert!(!a.is_matching("folder/data_1.ipc"))
    }
}
