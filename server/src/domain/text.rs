//! Text helpers. Lengths are counted in Unicode code points, the way a person
//! counts characters: an emoji is one character, not several bytes.

pub fn char_count(text: &str) -> usize {
    text.chars().count()
}

/// Cuts `text` to at most `max` code points.
pub fn truncate_chars(text: &str, max: usize) -> String {
    match text.char_indices().nth(max) {
        Some((index, _)) => text[..index].to_string(),
        None => text.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lengths_count_code_points() {
        assert_eq!(char_count("a\u{1F600}b"), 3);
        assert_eq!(truncate_chars("a\u{1F600}bc", 2), "a\u{1F600}");
        assert_eq!(truncate_chars("abc", 10), "abc");
    }
}
