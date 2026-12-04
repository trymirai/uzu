use std::io;

struct JsonSeparators<'a> {
    item: &'a str,
    key: &'a str,
}

impl serde_json::ser::Formatter for JsonSeparators<'_> {
    fn begin_object_value<W: ?Sized + io::Write>(
        &mut self,
        writer: &mut W,
    ) -> io::Result<()> {
        writer.write_all(self.key.as_bytes())
    }

    fn begin_array_value<W: ?Sized + io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(self.item.as_bytes())
        }
    }

    fn begin_object_key<W: ?Sized + io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(self.item.as_bytes())
        }
    }
}

/// Serialize model prompt JSON with Python-style separators and without HTML escaping.
pub fn to_json(
    value: &minijinja::Value,
    indent: Option<minijinja::Value>,
    args: minijinja::value::Kwargs,
) -> Result<minijinja::Value, minijinja::Error> {
    let indent = match indent {
        Some(indent) => Some(indent),
        None => args.get("indent")?,
    };
    let indent = match indent {
        None => None,
        Some(ref val) => match bool::try_from(val.clone()).ok() {
            Some(true) => Some(2),
            Some(false) => None,
            None => Some(usize::try_from(val.clone())?),
        },
    };
    let sort_keys = args.get::<Option<bool>>("sort_keys")?.unwrap_or(false);
    let separators = args.get::<Option<Vec<String>>>("separators")?;
    args.assert_all_used()?;
    let separators = match separators.as_deref() {
        None => JsonSeparators {
            item: ", ",
            key: ": ",
        },
        Some([item, key]) if indent.is_none() => JsonSeparators {
            item,
            key,
        },
        _ => {
            return Err(minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                "tojson requires two separators and no indent when separators are specified",
            ));
        },
    };
    let sorted;
    let value = if sort_keys {
        let mut json = serde_json::to_value(value).map_err(|e| {
            minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, "cannot serialize to JSON").with_source(e)
        })?;
        json.sort_all_objects();
        sorted = minijinja::Value::from(minijinja::value::Serde(&json));
        &sorted
    } else {
        value
    };
    if let Some(indent) = indent {
        let mut out = Vec::<u8>::new();
        let indentation = " ".repeat(indent);
        let formatter = serde_json::ser::PrettyFormatter::with_indent(indentation.as_bytes());
        let mut s = serde_json::Serializer::with_formatter(&mut out, formatter);
        serde::Serialize::serialize(&value, &mut s).map(|_| unsafe { String::from_utf8_unchecked(out) })
    } else {
        let mut out = Vec::<u8>::new();
        let mut s = serde_json::Serializer::with_formatter(&mut out, separators);
        serde::Serialize::serialize(&value, &mut s).map(|_| unsafe { String::from_utf8_unchecked(out) })
    }
    .map_err(|err| {
        minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, "cannot serialize to JSON").with_source(err)
    })
    .map(minijinja::Value::from_safe_string)
}
