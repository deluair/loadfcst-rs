//! Zero-dependency RFC-4180 CSV parser/writer (in-memory & streaming), minimal JSON
//! serializer, and domain data schemas.

use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::calendar::fahrenheit_to_celsius;
use crate::error::{LoadfcstError, Result};

/// In-memory tabular CSV representation.
#[derive(Debug, Clone)]
pub struct CsvTable {
    /// Column header names.
    pub headers: Vec<String>,
    /// Parsed data rows (each row has length equal to `headers.len()`).
    pub rows: Vec<Vec<String>>,
}

impl CsvTable {
    /// Looks up the zero-based column index for `header_name`.
    pub fn column_index(&self, header_name: &str) -> Option<usize> {
        self.headers.iter().position(|h| h == header_name)
    }

    /// Looks up the first matching column index among candidate header aliases (case-insensitive).
    pub fn find_column_any(&self, candidates: &[&str]) -> Option<usize> {
        for cand in candidates {
            if let Some(pos) = self
                .headers
                .iter()
                .position(|h| h.trim().eq_ignore_ascii_case(cand))
            {
                return Some(pos);
            }
        }
        None
    }

    /// Parses a named column into a `Vec<f64>`.
    pub fn parse_f64_column(&self, header_name: &str) -> Result<Vec<f64>> {
        let idx = self
            .column_index(header_name)
            .ok_or_else(|| LoadfcstError::ParseError {
                line: Some(1),
                message: format!("missing required column '{header_name}'"),
            })?;
        let mut out = Vec::with_capacity(self.rows.len());
        for (i, row) in self.rows.iter().enumerate() {
            let raw = row.get(idx).ok_or_else(|| LoadfcstError::ParseError {
                line: Some(i + 2),
                message: format!("row {} missing column index {idx}", i + 2),
            })?;
            let val: f64 = raw.trim().parse().map_err(|_| LoadfcstError::ParseError {
                line: Some(i + 2),
                message: format!("invalid f64 '{raw}' in column '{header_name}'"),
            })?;
            if !val.is_finite() {
                return Err(LoadfcstError::NonFiniteValue {
                    context: format!("CSV column '{header_name}' row {}", i + 2),
                });
            }
            out.push(val);
        }
        Ok(out)
    }

    /// Parses a named column into a `Vec<i64>`.
    pub fn parse_i64_column(&self, header_name: &str) -> Result<Vec<i64>> {
        let idx = self
            .column_index(header_name)
            .ok_or_else(|| LoadfcstError::ParseError {
                line: Some(1),
                message: format!("missing required column '{header_name}'"),
            })?;
        let mut out = Vec::with_capacity(self.rows.len());
        for (i, row) in self.rows.iter().enumerate() {
            let raw = row.get(idx).ok_or_else(|| LoadfcstError::ParseError {
                line: Some(i + 2),
                message: format!("row {} missing column index {idx}", i + 2),
            })?;
            let val: i64 = raw.trim().parse().map_err(|_| LoadfcstError::ParseError {
                line: Some(i + 2),
                message: format!("invalid i64 '{raw}' in column '{header_name}'"),
            })?;
            out.push(val);
        }
        Ok(out)
    }

    /// Extracts a named string column into a `Vec<String>`.
    pub fn parse_string_column(&self, header_name: &str) -> Result<Vec<String>> {
        let idx = self
            .column_index(header_name)
            .ok_or_else(|| LoadfcstError::ParseError {
                line: Some(1),
                message: format!("missing required column '{header_name}'"),
            })?;
        let mut out = Vec::with_capacity(self.rows.len());
        for (i, row) in self.rows.iter().enumerate() {
            let raw = row.get(idx).ok_or_else(|| LoadfcstError::ParseError {
                line: Some(i + 2),
                message: format!("row {} missing column index {idx}", i + 2),
            })?;
            out.push(raw.clone());
        }
        Ok(out)
    }
}

/// Streaming RFC-4180 CSV row reader operating over any `BufRead` source without loading the
/// entire file into memory.
pub struct StreamingCsvReader<R: BufRead> {
    reader: R,
    headers: Vec<String>,
    line_no: usize,
    buf: String,
}

impl<R: BufRead> StreamingCsvReader<R> {
    /// Initializes a streaming reader by parsing the CSV header row.
    pub fn new(mut reader: R) -> Result<Self> {
        let mut line_no = 0_usize;
        let mut buf = String::new();
        let headers = read_next_record(&mut reader, &mut buf, &mut line_no)?.ok_or_else(|| {
            LoadfcstError::ParseError {
                line: Some(1),
                message: "CSV stream is empty".to_string(),
            }
        })?;
        Ok(Self {
            reader,
            headers,
            line_no,
            buf,
        })
    }

    /// Returns the parsed column header names.
    pub fn headers(&self) -> &[String] {
        &self.headers
    }

    /// Returns the current 1-based line number in the underlying CSV stream.
    #[inline]
    pub fn line_number(&self) -> usize {
        self.line_no
    }

    /// Looks up the zero-based column index matching `header_name` (exact match).
    pub fn column_index(&self, header_name: &str) -> Option<usize> {
        self.headers.iter().position(|h| h == header_name)
    }

    /// Looks up the first matching column index among candidate aliases (case-insensitive).
    pub fn find_column_any(&self, candidates: &[&str]) -> Option<usize> {
        for cand in candidates {
            if let Some(pos) = self
                .headers
                .iter()
                .position(|h| h.trim().eq_ignore_ascii_case(cand))
            {
                return Some(pos);
            }
        }
        None
    }

    /// Parses cell `col_idx` from a streamed `row` as a finite `f64`.
    pub fn parse_f64_cell(&self, row: &[String], col_idx: usize) -> Result<f64> {
        let raw = row.get(col_idx).ok_or_else(|| LoadfcstError::ParseError {
            line: Some(self.line_no),
            message: format!("column index {col_idx} out of bounds"),
        })?;
        let val: f64 = raw.trim().parse().map_err(|_| LoadfcstError::ParseError {
            line: Some(self.line_no),
            message: format!("invalid f64 '{raw}' in column {col_idx}"),
        })?;
        if !val.is_finite() {
            return Err(LoadfcstError::NonFiniteValue {
                context: format!("CSV line {} col {col_idx}", self.line_no),
            });
        }
        Ok(val)
    }

    /// Parses cell `col_idx` from a streamed `row` as an `i64`.
    pub fn parse_i64_cell(&self, row: &[String], col_idx: usize) -> Result<i64> {
        let raw = row.get(col_idx).ok_or_else(|| LoadfcstError::ParseError {
            line: Some(self.line_no),
            message: format!("column index {col_idx} out of bounds"),
        })?;
        raw.trim().parse().map_err(|_| LoadfcstError::ParseError {
            line: Some(self.line_no),
            message: format!("invalid i64 '{raw}' in column {col_idx}"),
        })
    }

    /// Extracts cell `col_idx` from a streamed `row` as a trimmed `&str`.
    pub fn parse_str_cell<'a>(&self, row: &'a [String], col_idx: usize) -> Result<&'a str> {
        let raw = row.get(col_idx).ok_or_else(|| LoadfcstError::ParseError {
            line: Some(self.line_no),
            message: format!("column index {col_idx} out of bounds"),
        })?;
        Ok(raw.trim())
    }

    /// Reads the next CSV record, validating column count against the header.
    pub fn next_row(&mut self) -> Result<Option<Vec<String>>> {
        let expected = self.headers.len();
        let Some(row) = read_next_record(&mut self.reader, &mut self.buf, &mut self.line_no)?
        else {
            return Ok(None);
        };
        if row.len() != expected {
            return Err(LoadfcstError::ParseError {
                line: Some(self.line_no),
                message: format!("expected {expected} columns, found {}", row.len()),
            });
        }
        Ok(Some(row))
    }
}

fn read_next_record<R: BufRead>(
    reader: &mut R,
    buf: &mut String,
    line_no: &mut usize,
) -> Result<Option<Vec<String>>> {
    let mut record = String::new();
    let mut in_quotes = false;
    loop {
        buf.clear();
        let bytes = reader.read_line(buf)?;
        if bytes == 0 {
            if record.is_empty() {
                return Ok(None);
            }
            if in_quotes {
                return Err(LoadfcstError::ParseError {
                    line: Some(*line_no),
                    message: "unterminated quoted CSV field".to_string(),
                });
            }
            break;
        }
        *line_no += 1;
        if record.is_empty() && buf.trim_matches(['\r', '\n']).is_empty() {
            continue;
        }
        for ch in buf.chars() {
            if ch == '"' {
                in_quotes = !in_quotes;
            }
        }
        record.push_str(buf);
        if !in_quotes {
            break;
        }
    }

    let trimmed = record.trim_end_matches(['\r', '\n']);
    let mut row = Vec::new();
    let mut field = String::new();
    let mut quoted = false;
    let mut chars = trimmed.chars().peekable();
    while let Some(ch) = chars.next() {
        if quoted {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    let _ = chars.next();
                    field.push('"');
                } else {
                    quoted = false;
                }
            } else {
                field.push(ch);
            }
        } else {
            match ch {
                '"' if field.is_empty() => quoted = true,
                ',' => row.push(std::mem::take(&mut field)),
                other => field.push(other),
            }
        }
    }
    row.push(field);
    Ok(Some(row))
}

/// Parses an RFC-4180 CSV string (supporting quoted fields, escaped quotes `""`, and CRLF/LF).
pub fn parse_csv(input: &str) -> Result<CsvTable> {
    let mut records: Vec<Vec<String>> = Vec::new();
    let mut current_row: Vec<String> = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let mut chars = input.chars().peekable();
    let mut line_no: usize = 1;

    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    let _ = chars.next();
                    field.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                if ch == '\n' {
                    line_no += 1;
                }
                field.push(ch);
            }
        } else {
            match ch {
                '"' if field.is_empty() => {
                    in_quotes = true;
                }
                ',' => {
                    current_row.push(std::mem::take(&mut field));
                }
                '\r' => {
                    if chars.peek() == Some(&'\n') {
                        let _ = chars.next();
                    }
                    current_row.push(std::mem::take(&mut field));
                    if !(current_row.len() == 1 && current_row[0].is_empty()) {
                        records.push(std::mem::take(&mut current_row));
                    } else {
                        current_row.clear();
                    }
                    line_no += 1;
                }
                '\n' => {
                    current_row.push(std::mem::take(&mut field));
                    if !(current_row.len() == 1 && current_row[0].is_empty()) {
                        records.push(std::mem::take(&mut current_row));
                    } else {
                        current_row.clear();
                    }
                    line_no += 1;
                }
                other => field.push(other),
            }
        }
    }

    if in_quotes {
        return Err(LoadfcstError::ParseError {
            line: Some(line_no),
            message: "unterminated quoted CSV field".to_string(),
        });
    }
    if !field.is_empty() || !current_row.is_empty() {
        current_row.push(field);
        records.push(current_row);
    }

    if records.is_empty() {
        return Err(LoadfcstError::ParseError {
            line: Some(1),
            message: "CSV input is empty".to_string(),
        });
    }

    let mut iter = records.into_iter();
    let headers = iter.next().ok_or_else(|| LoadfcstError::ParseError {
        line: Some(1),
        message: "missing CSV header row".to_string(),
    })?;
    let expected_cols = headers.len();
    let mut rows = Vec::new();
    for (idx, row) in iter.enumerate() {
        if row.len() != expected_cols {
            return Err(LoadfcstError::ParseError {
                line: Some(idx + 2),
                message: format!("expected {} columns, found {}", expected_cols, row.len()),
            });
        }
        rows.push(row);
    }

    Ok(CsvTable { headers, rows })
}

/// Reads and parses a CSV file from disk.
pub fn read_csv_file(path: &Path) -> Result<CsvTable> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);
    let mut buf = String::new();
    reader.read_to_string(&mut buf)?;
    parse_csv(&buf)
}

/// Writes a [`CsvTable`] to disk using RFC-4180 quoting rules.
pub fn write_csv_file(path: &Path, table: &CsvTable) -> Result<()> {
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    write_csv_row(&mut writer, &table.headers)?;
    for row in &table.rows {
        write_csv_row(&mut writer, row)?;
    }
    writer.flush()?;
    Ok(())
}

fn write_csv_row<W: Write>(writer: &mut W, row: &[String]) -> Result<()> {
    for (idx, field) in row.iter().enumerate() {
        if idx > 0 {
            writer.write_all(b",")?;
        }
        if field.contains(',')
            || field.contains('"')
            || field.contains('\n')
            || field.contains('\r')
        {
            writer.write_all(b"\"")?;
            for ch in field.chars() {
                if ch == '"' {
                    writer.write_all(b"\"\"")?;
                } else {
                    let mut buf = [0_u8; 4];
                    writer.write_all(ch.encode_utf8(&mut buf).as_bytes())?;
                }
            }
            writer.write_all(b"\"")?;
        } else {
            writer.write_all(field.as_bytes())?;
        }
    }
    writer.write_all(b"\n")?;
    Ok(())
}

/// Lightweight zero-dependency JSON AST for structured CLI and benchmark reporting.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// JSON number (`f64`; non-finite values serialize as `null`).
    Number(f64),
    /// JSON signed integer (`i64`).
    Int(i64),
    /// JSON string.
    String(String),
    /// JSON array.
    Array(Vec<JsonValue>),
    /// Ordered JSON object entries.
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    /// Serializes this value into a compact JSON string.
    pub fn to_compact_string(&self) -> String {
        let mut out = String::new();
        self.write_formatted(&mut out, false, 0);
        out
    }

    /// Serializes this value into an indented, human-readable JSON string.
    pub fn to_pretty_string(&self) -> String {
        let mut out = String::new();
        self.write_formatted(&mut out, true, 0);
        out
    }

    /// Parses a UTF-8 JSON document into a [`JsonValue`] (zero external dependencies).
    pub fn parse(input: &str) -> Result<Self> {
        let bytes = input.as_bytes();
        let mut pos = 0_usize;
        skip_json_ws(bytes, &mut pos);
        let val = parse_json_value(bytes, &mut pos)?;
        skip_json_ws(bytes, &mut pos);
        if pos != bytes.len() {
            return Err(LoadfcstError::ParseError {
                line: None,
                message: format!("trailing characters in JSON at byte {pos}"),
            });
        }
        Ok(val)
    }

    fn write_formatted(&self, out: &mut String, pretty: bool, indent: usize) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Int(i) => {
                let _ = write!(out, "{i}");
            }
            Self::Number(x) => {
                if x.is_finite() {
                    let _ = write!(out, "{x}");
                } else {
                    out.push_str("null");
                }
            }
            Self::String(s) => write_json_escaped(out, s),
            Self::Array(items) => {
                if items.is_empty() {
                    out.push_str("[]");
                    return;
                }
                out.push('[');
                for (idx, item) in items.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    if pretty {
                        out.push('\n');
                        push_indent(out, indent + 2);
                    }
                    item.write_formatted(out, pretty, indent + 2);
                }
                if pretty {
                    out.push('\n');
                    push_indent(out, indent);
                }
                out.push(']');
            }
            Self::Object(entries) => {
                if entries.is_empty() {
                    out.push_str("{}");
                    return;
                }
                out.push('{');
                for (idx, (key, val)) in entries.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    if pretty {
                        out.push('\n');
                        push_indent(out, indent + 2);
                    }
                    write_json_escaped(out, key);
                    out.push_str(if pretty { ": " } else { ":" });
                    val.write_formatted(out, pretty, indent + 2);
                }
                if pretty {
                    out.push('\n');
                    push_indent(out, indent);
                }
                out.push('}');
            }
        }
    }
}

fn push_indent(out: &mut String, spaces: usize) {
    for _ in 0..spaces {
        out.push(' ');
    }
}

fn write_json_escaped(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn skip_json_ws(bytes: &[u8], pos: &mut usize) {
    while *pos < bytes.len() && matches!(bytes[*pos], b' ' | b'\t' | b'\r' | b'\n') {
        *pos += 1;
    }
}

fn parse_json_value(bytes: &[u8], pos: &mut usize) -> Result<JsonValue> {
    skip_json_ws(bytes, pos);
    let Some(&b) = bytes.get(*pos) else {
        return Err(LoadfcstError::ParseError {
            line: None,
            message: "unexpected end of JSON input".to_string(),
        });
    };
    match b {
        b'n' => {
            if bytes.get(*pos..*pos + 4) == Some(b"null") {
                *pos += 4;
                Ok(JsonValue::Null)
            } else {
                Err(LoadfcstError::ParseError {
                    line: None,
                    message: format!("invalid JSON literal at byte {}", *pos),
                })
            }
        }
        b't' => {
            if bytes.get(*pos..*pos + 4) == Some(b"true") {
                *pos += 4;
                Ok(JsonValue::Bool(true))
            } else {
                Err(LoadfcstError::ParseError {
                    line: None,
                    message: format!("invalid JSON literal at byte {}", *pos),
                })
            }
        }
        b'f' => {
            if bytes.get(*pos..*pos + 5) == Some(b"false") {
                *pos += 5;
                Ok(JsonValue::Bool(false))
            } else {
                Err(LoadfcstError::ParseError {
                    line: None,
                    message: format!("invalid JSON literal at byte {}", *pos),
                })
            }
        }
        b'"' => Ok(JsonValue::String(parse_json_string(bytes, pos)?)),
        b'[' => {
            *pos += 1;
            skip_json_ws(bytes, pos);
            let mut items = Vec::new();
            if bytes.get(*pos) == Some(&b']') {
                *pos += 1;
                return Ok(JsonValue::Array(items));
            }
            loop {
                items.push(parse_json_value(bytes, pos)?);
                skip_json_ws(bytes, pos);
                match bytes.get(*pos) {
                    Some(&b',') => {
                        *pos += 1;
                    }
                    Some(&b']') => {
                        *pos += 1;
                        break;
                    }
                    _ => {
                        return Err(LoadfcstError::ParseError {
                            line: None,
                            message: format!("expected ',' or ']' in JSON array at byte {}", *pos),
                        })
                    }
                }
            }
            Ok(JsonValue::Array(items))
        }
        b'{' => {
            *pos += 1;
            skip_json_ws(bytes, pos);
            let mut entries = Vec::new();
            if bytes.get(*pos) == Some(&b'}') {
                *pos += 1;
                return Ok(JsonValue::Object(entries));
            }
            loop {
                skip_json_ws(bytes, pos);
                let key = parse_json_string(bytes, pos)?;
                skip_json_ws(bytes, pos);
                if bytes.get(*pos) != Some(&b':') {
                    return Err(LoadfcstError::ParseError {
                        line: None,
                        message: format!("expected ':' after JSON object key at byte {}", *pos),
                    });
                }
                *pos += 1;
                let val = parse_json_value(bytes, pos)?;
                entries.push((key, val));
                skip_json_ws(bytes, pos);
                match bytes.get(*pos) {
                    Some(&b',') => {
                        *pos += 1;
                    }
                    Some(&b'}') => {
                        *pos += 1;
                        break;
                    }
                    _ => {
                        return Err(LoadfcstError::ParseError {
                            line: None,
                            message: format!(
                                "expected ',' or '}}' in JSON object at byte {}",
                                *pos
                            ),
                        })
                    }
                }
            }
            Ok(JsonValue::Object(entries))
        }
        b'-' | b'0'..=b'9' => {
            let start = *pos;
            if bytes[*pos] == b'-' {
                *pos += 1;
            }
            let mut is_float = false;
            while *pos < bytes.len() {
                match bytes[*pos] {
                    b'0'..=b'9' => *pos += 1,
                    b'.' | b'e' | b'E' | b'+' | b'-' => {
                        is_float = true;
                        *pos += 1;
                    }
                    _ => break,
                }
            }
            let slice = std::str::from_utf8(&bytes[start..*pos]).map_err(|_| {
                LoadfcstError::ParseError {
                    line: None,
                    message: "invalid UTF-8 in JSON number".to_string(),
                }
            })?;
            if !is_float {
                if let Ok(iv) = slice.parse::<i64>() {
                    return Ok(JsonValue::Int(iv));
                }
            }
            let fv: f64 = slice.parse().map_err(|_| LoadfcstError::ParseError {
                line: None,
                message: format!("invalid JSON number '{slice}'"),
            })?;
            Ok(JsonValue::Number(fv))
        }
        _ => Err(LoadfcstError::ParseError {
            line: None,
            message: format!("unexpected JSON character '{}' at byte {}", b as char, *pos),
        }),
    }
}

fn parse_json_string(bytes: &[u8], pos: &mut usize) -> Result<String> {
    if bytes.get(*pos) != Some(&b'"') {
        return Err(LoadfcstError::ParseError {
            line: None,
            message: format!("expected '\"' at byte {}", *pos),
        });
    }
    *pos += 1;
    let mut out = String::new();
    while *pos < bytes.len() {
        let b = bytes[*pos];
        if b == b'"' {
            *pos += 1;
            return Ok(out);
        }
        if b == b'\\' {
            *pos += 1;
            let Some(&esc) = bytes.get(*pos) else {
                return Err(LoadfcstError::ParseError {
                    line: None,
                    message: "unterminated JSON escape sequence".to_string(),
                });
            };
            *pos += 1;
            match esc {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'b' => out.push('\u{0008}'),
                b'f' => out.push('\u{000C}'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'u' => {
                    let hex =
                        bytes
                            .get(*pos..*pos + 4)
                            .ok_or_else(|| LoadfcstError::ParseError {
                                line: None,
                                message: "truncated \\uXXXX escape in JSON".to_string(),
                            })?;
                    let hex_str =
                        std::str::from_utf8(hex).map_err(|_| LoadfcstError::ParseError {
                            line: None,
                            message: "invalid hex escape in JSON".to_string(),
                        })?;
                    let code = u32::from_str_radix(hex_str, 16).map_err(|_| {
                        LoadfcstError::ParseError {
                            line: None,
                            message: format!("invalid \\u{hex_str} escape in JSON"),
                        }
                    })?;
                    let ch = char::from_u32(code).ok_or_else(|| LoadfcstError::ParseError {
                        line: None,
                        message: format!("invalid Unicode scalar \\u{hex_str} in JSON"),
                    })?;
                    out.push(ch);
                    *pos += 4;
                }
                other => {
                    return Err(LoadfcstError::ParseError {
                        line: None,
                        message: format!("invalid JSON escape '\\{}'", other as char),
                    })
                }
            }
        } else {
            let tail =
                std::str::from_utf8(&bytes[*pos..]).map_err(|_| LoadfcstError::ParseError {
                    line: None,
                    message: "invalid UTF-8 in JSON string".to_string(),
                })?;
            let Some(ch) = tail.chars().next() else {
                break;
            };
            out.push(ch);
            *pos += ch.len_utf8();
        }
    }
    Err(LoadfcstError::ParseError {
        line: None,
        message: "unterminated JSON string".to_string(),
    })
}

/// Single hourly electricity load and dry-bulb temperature observation.
#[derive(Debug, Clone, PartialEq)]
pub struct HourlyLoadRecord {
    /// Sequential observation index (1-based time trend `t`).
    pub time_index: usize,
    /// Calendar year (e.g., 2020..=2024).
    pub year: i32,
    /// Month of year (`1..=12`).
    pub month: u8,
    /// Day of month (`1..=31`).
    pub day: u8,
    /// Day of week (`0 = Monday, ..., 6 = Sunday`).
    pub day_of_week: u8,
    /// Hour of day (`0..=23`).
    pub hour: u8,
    /// Whether the day is a public holiday.
    pub is_holiday: bool,
    /// Electricity demand in MW.
    pub load_mw: f64,
    /// Dry-bulb ambient temperature in degrees Celsius.
    pub temp_c: f64,
}

/// Daily aggregated electricity load and weather observation (NOAA GHCN + EIA daily format).
#[derive(Debug, Clone, PartialEq)]
pub struct DailyClimateLoadRecord {
    /// ISO date string (`YYYY-MM-DD`).
    pub date: String,
    /// Calendar year.
    pub year: i32,
    /// Month (`1..=12`).
    pub month: u8,
    /// Day of week (`0 = Monday, ..., 6 = Sunday`).
    pub day_of_week: u8,
    /// Daily electricity demand (MWh or average MW).
    pub load: f64,
    /// Daily mean dry-bulb temperature in degrees Celsius.
    pub temp_mean_c: f64,
    /// Optional daily maximum temperature in degrees Celsius.
    pub temp_max_c: Option<f64>,
    /// Optional daily minimum temperature in degrees Celsius.
    pub temp_min_c: Option<f64>,
}

/// Panel observation for multi-region climate-damage regressions with Driscoll-Kraay SEs.
#[derive(Debug, Clone, PartialEq)]
pub struct PanelClimateLoadRecord {
    /// Cross-sectional balancing authority, state, or utility identifier.
    pub unit_id: usize,
    /// Discrete time period identifier (day, month, or year index).
    pub time_id: usize,
    /// Response variable (e.g., log electricity demand or load MW).
    pub load: f64,
    /// Temperature in degrees Celsius.
    pub temp_c: f64,
    /// Optional additional exogenous controls `Z_it`.
    pub controls: Vec<f64>,
}

/// Summary statistics for an ingested hourly or daily load-temperature dataset.
#[derive(Debug, Clone)]
pub struct DatasetSummary {
    /// Total number of valid records.
    pub n_obs: usize,
    /// Minimum observed load.
    pub min_load: f64,
    /// Mean observed load.
    pub mean_load: f64,
    /// Maximum observed load.
    pub max_load: f64,
    /// Minimum observed temperature in degrees Celsius.
    pub min_temp_c: f64,
    /// Mean observed temperature in degrees Celsius.
    pub mean_temp_c: f64,
    /// Maximum observed temperature in degrees Celsius.
    pub max_temp_c: f64,
}

/// Sakamoto's algorithm returning day of week `0 = Monday, ..., 6 = Sunday`.
fn day_of_week_monday_zero(year: i32, month: u8, day: u8) -> u8 {
    const OFFSETS: [i32; 12] = [0, 3, 2, 5, 0, 3, 5, 1, 4, 6, 2, 4];
    let y = if month < 3 { year - 1 } else { year };
    let m = (month as usize).saturating_sub(1).min(11);
    let sun_zero = (y + y / 4 - y / 100 + y / 400 + OFFSETS[m] + i32::from(day)).rem_euclid(7);
    ((sun_zero + 6) % 7) as u8
}

fn parse_iso_timestamp(raw: &str, line_no: usize) -> Result<(i32, u8, u8, u8, u8)> {
    let trimmed = raw.trim();
    let (date_part, time_part) = trimmed
        .split_once('T')
        .or_else(|| trimmed.split_once(' '))
        .unwrap_or((trimmed, "00:00:00"));
    let mut date_iter = date_part.split('-');
    let year: i32 = date_iter
        .next()
        .ok_or_else(|| LoadfcstError::ParseError {
            line: Some(line_no),
            message: format!("invalid timestamp '{raw}'"),
        })?
        .parse()?;
    let month: u8 = date_iter
        .next()
        .ok_or_else(|| LoadfcstError::ParseError {
            line: Some(line_no),
            message: format!("invalid timestamp '{raw}'"),
        })?
        .parse()?;
    let day: u8 = date_iter
        .next()
        .ok_or_else(|| LoadfcstError::ParseError {
            line: Some(line_no),
            message: format!("invalid timestamp '{raw}'"),
        })?
        .parse()?;
    let hour_str = time_part.split(':').next().unwrap_or("0");
    let hour: u8 = hour_str
        .trim()
        .parse()
        .map_err(|_| LoadfcstError::ParseError {
            line: Some(line_no),
            message: format!("invalid hour in timestamp '{raw}'"),
        })?;
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) || hour > 23 {
        return Err(LoadfcstError::ParseError {
            line: Some(line_no),
            message: format!("out-of-range calendar timestamp '{raw}'"),
        });
    }
    let dow = day_of_week_monday_zero(year, month, day);
    Ok((year, month, day, dow, hour))
}

fn parse_bool_flag(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "t" | "yes" | "y"
    )
}

/// Loads hourly load-temperature records from a CSV file (streaming via [`StreamingCsvReader`]).
///
/// Accepts either explicit calendar columns (`time_index,year,month,day,day_of_week,hour,is_holiday,load_mw,temp_c`)
/// or timestamped columns (`timestamp`/`datetime` + `load_mw`/`load` + `temp_c`/`temp_f`).
pub fn load_hourly_csv(path: &Path) -> Result<Vec<HourlyLoadRecord>> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut csv = StreamingCsvReader::new(reader)?;
    let headers: Vec<String> = csv.headers().to_vec();

    let find = |aliases: &[&str]| -> Option<usize> {
        for alias in aliases {
            if let Some(pos) = headers
                .iter()
                .position(|h| h.trim().eq_ignore_ascii_case(alias))
            {
                return Some(pos);
            }
        }
        None
    };

    let idx_load = find(&["load_mw", "load", "demand_mw", "demand"]).ok_or_else(|| {
        LoadfcstError::ParseError {
            line: Some(1),
            message: "missing required load column (expected load_mw, load, or demand_mw)"
                .to_string(),
        }
    })?;
    let idx_temp_c = find(&["temp_c", "temperature_c", "t_c", "dry_bulb_c"]);
    let idx_temp_f = find(&["temp_f", "temperature_f", "t_f", "dry_bulb_f"]);
    let (idx_temp, is_fahrenheit) = match (idx_temp_c, idx_temp_f) {
        (Some(c), _) => (c, false),
        (None, Some(f)) => (f, true),
        (None, None) => {
            return Err(LoadfcstError::ParseError {
                line: Some(1),
                message: "missing required temperature column (expected temp_c or temp_f)"
                    .to_string(),
            })
        }
    };

    let idx_time = find(&["time_index", "t", "obs_id"]);
    let idx_ts = find(&["timestamp", "datetime", "date_time", "date"]);
    let idx_year = find(&["year"]);
    let idx_month = find(&["month"]);
    let idx_day = find(&["day"]);
    let idx_dow = find(&["day_of_week", "dow", "weekday"]);
    let idx_hour = find(&["hour"]);
    let idx_hol = find(&["is_holiday", "holiday"]);

    let mut records = Vec::new();
    let mut row_num = 0_usize;

    while let Some(row) = csv.next_row()? {
        row_num += 1;
        let line_no = row_num + 1;

        let load_mw: f64 = row[idx_load]
            .trim()
            .parse()
            .map_err(|_| LoadfcstError::ParseError {
                line: Some(line_no),
                message: format!("invalid load_mw '{}'", row[idx_load]),
            })?;
        let raw_temp: f64 =
            row[idx_temp]
                .trim()
                .parse()
                .map_err(|_| LoadfcstError::ParseError {
                    line: Some(line_no),
                    message: format!("invalid temperature '{}'", row[idx_temp]),
                })?;
        let temp_c = if is_fahrenheit {
            fahrenheit_to_celsius(raw_temp)
        } else {
            raw_temp
        };
        if !load_mw.is_finite() || !temp_c.is_finite() {
            return Err(LoadfcstError::NonFiniteValue {
                context: format!("load_hourly_csv line {line_no}"),
            });
        }

        let (year, month, day, day_of_week, hour) =
            if let (Some(ym), Some(mm), Some(hm)) = (idx_year, idx_month, idx_hour) {
                let y: i32 = row[ym]
                    .trim()
                    .parse()
                    .map_err(|_| LoadfcstError::ParseError {
                        line: Some(line_no),
                        message: format!("invalid year '{}'", row[ym]),
                    })?;
                let m: u8 = row[mm]
                    .trim()
                    .parse()
                    .map_err(|_| LoadfcstError::ParseError {
                        line: Some(line_no),
                        message: format!("invalid month '{}'", row[mm]),
                    })?;
                let d: u8 = if let Some(dm) = idx_day {
                    row[dm]
                        .trim()
                        .parse()
                        .map_err(|_| LoadfcstError::ParseError {
                            line: Some(line_no),
                            message: format!("invalid day '{}'", row[dm]),
                        })?
                } else {
                    1
                };
                let h: u8 = row[hm]
                    .trim()
                    .parse()
                    .map_err(|_| LoadfcstError::ParseError {
                        line: Some(line_no),
                        message: format!("invalid hour '{}'", row[hm]),
                    })?;
                let dw: u8 = if let Some(dwm) = idx_dow {
                    row[dwm]
                        .trim()
                        .parse()
                        .map_err(|_| LoadfcstError::ParseError {
                            line: Some(line_no),
                            message: format!("invalid day_of_week '{}'", row[dwm]),
                        })?
                } else {
                    day_of_week_monday_zero(y, m, d)
                };
                (y, m, d, dw, h)
            } else if let Some(ts_col) = idx_ts {
                parse_iso_timestamp(&row[ts_col], line_no)?
            } else {
                return Err(LoadfcstError::ParseError {
                    line: Some(1),
                    message: "CSV must include either (year, month, hour) or timestamp column"
                        .to_string(),
                });
            };

        if !(1..=12).contains(&month) || day_of_week > 6 || hour > 23 {
            return Err(LoadfcstError::ParseError {
                line: Some(line_no),
                message: format!(
                    "out-of-range calendar fields: month={month}, dow={day_of_week}, hour={hour}"
                ),
            });
        }

        let time_index = if let Some(tc) = idx_time {
            row[tc]
                .trim()
                .parse()
                .map_err(|_| LoadfcstError::ParseError {
                    line: Some(line_no),
                    message: format!("invalid time_index '{}'", row[tc]),
                })?
        } else {
            row_num
        };
        let is_holiday = idx_hol.map(|hc| parse_bool_flag(&row[hc])).unwrap_or(false);

        records.push(HourlyLoadRecord {
            time_index,
            year,
            month,
            day,
            day_of_week,
            hour,
            is_holiday,
            load_mw,
            temp_c,
        });
    }

    if records.is_empty() {
        return Err(LoadfcstError::InsufficientObservations {
            required: 1,
            actual: 0,
        });
    }
    Ok(records)
}

/// Writes hourly load-temperature records to a CSV file in canonical schema.
pub fn write_hourly_csv(path: &Path, records: &[HourlyLoadRecord]) -> Result<()> {
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    writeln!(
        writer,
        "time_index,year,month,day,day_of_week,hour,is_holiday,load_mw,temp_c"
    )?;
    for r in records {
        writeln!(
            writer,
            "{},{},{},{},{},{},{},{:.6},{:.6}",
            r.time_index,
            r.year,
            r.month,
            r.day,
            r.day_of_week,
            r.hour,
            if r.is_holiday { 1 } else { 0 },
            r.load_mw,
            r.temp_c
        )?;
    }
    writer.flush()?;
    Ok(())
}

/// Summarizes an hourly load-temperature series.
pub fn summarize_hourly(records: &[HourlyLoadRecord]) -> Result<DatasetSummary> {
    if records.is_empty() {
        return Err(LoadfcstError::InsufficientObservations {
            required: 1,
            actual: 0,
        });
    }
    let mut min_load = f64::INFINITY;
    let mut max_load = f64::NEG_INFINITY;
    let mut min_temp = f64::INFINITY;
    let mut max_temp = f64::NEG_INFINITY;
    let mut loads = Vec::with_capacity(records.len());
    let mut temps = Vec::with_capacity(records.len());
    for rec in records {
        if !rec.load_mw.is_finite() || !rec.temp_c.is_finite() {
            return Err(LoadfcstError::NonFiniteValue {
                context: "summarize_hourly".to_string(),
            });
        }
        min_load = min_load.min(rec.load_mw);
        max_load = max_load.max(rec.load_mw);
        min_temp = min_temp.min(rec.temp_c);
        max_temp = max_temp.max(rec.temp_c);
        loads.push(rec.load_mw);
        temps.push(rec.temp_c);
    }
    let n = records.len() as f64;
    Ok(DatasetSummary {
        n_obs: records.len(),
        min_load,
        mean_load: crate::linalg::neumaier_sum(&loads) / n,
        max_load,
        min_temp_c: min_temp,
        mean_temp_c: crate::linalg::neumaier_sum(&temps) / n,
        max_temp_c: max_temp,
    })
}

/// Loads daily climate-load records (NOAA GHCN + EIA daily format) via [`StreamingCsvReader`].
pub fn load_daily_csv(path: &Path) -> Result<Vec<DailyClimateLoadRecord>> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut csv = StreamingCsvReader::new(reader)?;

    let idx_date = csv
        .find_column_any(&["date", "timestamp", "day_date"])
        .ok_or_else(|| LoadfcstError::ParseError {
            line: Some(1),
            message: "missing required date column".to_string(),
        })?;
    let idx_load = csv
        .find_column_any(&["load", "load_mwh", "load_mw", "demand_mwh", "demand"])
        .ok_or_else(|| LoadfcstError::ParseError {
            line: Some(1),
            message: "missing required daily load column".to_string(),
        })?;
    let idx_tc = csv.find_column_any(&["temp_mean_c", "temp_c", "tavg_c"]);
    let idx_tf = csv.find_column_any(&["temp_mean_f", "temp_f", "tavg_f"]);
    let (idx_temp, is_f) = match (idx_tc, idx_tf) {
        (Some(c), _) => (c, false),
        (None, Some(f)) => (f, true),
        (None, None) => {
            return Err(LoadfcstError::ParseError {
                line: Some(1),
                message: "missing required daily mean temperature column".to_string(),
            })
        }
    };
    let idx_tmax_c = csv.find_column_any(&["temp_max_c", "tmax_c"]);
    let idx_tmin_c = csv.find_column_any(&["temp_min_c", "tmin_c"]);

    let mut out = Vec::new();
    while let Some(row) = csv.next_row()? {
        let ln = csv.line_number();
        let date_str = csv.parse_str_cell(&row, idx_date)?.to_string();
        let (year, month, _day, day_of_week, _hr) = parse_iso_timestamp(&date_str, ln)?;
        let load = csv.parse_f64_cell(&row, idx_load)?;
        let raw_t = csv.parse_f64_cell(&row, idx_temp)?;
        let temp_mean_c = if is_f {
            fahrenheit_to_celsius(raw_t)
        } else {
            raw_t
        };
        let temp_max_c = match idx_tmax_c {
            Some(c) if !csv.parse_str_cell(&row, c)?.is_empty() => {
                Some(csv.parse_f64_cell(&row, c)?)
            }
            _ => None,
        };
        let temp_min_c = match idx_tmin_c {
            Some(c) if !csv.parse_str_cell(&row, c)?.is_empty() => {
                Some(csv.parse_f64_cell(&row, c)?)
            }
            _ => None,
        };
        out.push(DailyClimateLoadRecord {
            date: date_str,
            year,
            month,
            day_of_week,
            load,
            temp_mean_c,
            temp_max_c,
            temp_min_c,
        });
    }
    if out.is_empty() {
        return Err(LoadfcstError::InsufficientObservations {
            required: 1,
            actual: 0,
        });
    }
    Ok(out)
}

/// Loads panel climate-load observations for two-way fixed effects and Driscoll-Kraay estimation.
pub fn load_panel_csv(
    path: &Path,
    control_columns: &[&str],
) -> Result<Vec<PanelClimateLoadRecord>> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut csv = StreamingCsvReader::new(reader)?;

    let idx_unit = csv
        .find_column_any(&["unit_id", "state_id", "ba_id", "region_id"])
        .ok_or_else(|| LoadfcstError::ParseError {
            line: Some(1),
            message: "missing required unit_id column".to_string(),
        })?;
    let idx_time = csv
        .find_column_any(&["time_id", "period_id", "month_id", "t"])
        .ok_or_else(|| LoadfcstError::ParseError {
            line: Some(1),
            message: "missing required time_id column".to_string(),
        })?;
    let idx_load = csv
        .find_column_any(&["load", "log_load", "load_mwh", "load_mw", "netgen_mwh"])
        .ok_or_else(|| LoadfcstError::ParseError {
            line: Some(1),
            message: "missing required load column".to_string(),
        })?;
    let idx_temp = csv
        .find_column_any(&["temp_c", "temp_mean_c", "temperature_c"])
        .ok_or_else(|| LoadfcstError::ParseError {
            line: Some(1),
            message: "missing required temp_c column".to_string(),
        })?;

    let mut ctrl_indices = Vec::with_capacity(control_columns.len());
    for &cname in control_columns {
        let idx = csv
            .find_column_any(&[cname])
            .ok_or_else(|| LoadfcstError::ParseError {
                line: Some(1),
                message: format!("missing control column '{cname}'"),
            })?;
        ctrl_indices.push(idx);
    }

    let mut out = Vec::new();
    while let Some(row) = csv.next_row()? {
        let ln = csv.line_number();
        let u_i64 = csv.parse_i64_cell(&row, idx_unit)?;
        let t_i64 = csv.parse_i64_cell(&row, idx_time)?;
        if u_i64 < 0 || t_i64 < 0 {
            return Err(LoadfcstError::ParseError {
                line: Some(ln),
                message: "unit_id and time_id must be non-negative integers".to_string(),
            });
        }
        let load = csv.parse_f64_cell(&row, idx_load)?;
        let temp_c = csv.parse_f64_cell(&row, idx_temp)?;
        let mut controls = Vec::with_capacity(ctrl_indices.len());
        for &c_idx in &ctrl_indices {
            controls.push(csv.parse_f64_cell(&row, c_idx)?);
        }
        out.push(PanelClimateLoadRecord {
            unit_id: u_i64 as usize,
            time_id: t_i64 as usize,
            load,
            temp_c,
            controls,
        });
    }
    if out.is_empty() {
        return Err(LoadfcstError::InsufficientObservations {
            required: 1,
            actual: 0,
        });
    }
    Ok(out)
}
