//! Punctuation-aware bilingual text chunking for stable long-form synthesis.

/// Split long text into natural ~15–20 second synthesis chunks on sentence and clause
/// boundaries (Chinese & English), preventing acoustic drift and stop-head instability.
///
/// `max_units` bounds the approximate "weighted length" of each chunk, where each CJK
/// character counts as ~2 units and ASCII characters count as 1 unit (default 180 units
/// ≈ 90 Chinese characters ≈ 15–20 seconds of natural speech).
#[must_use]
pub fn chunk_text(text: &str, max_units: usize) -> Vec<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let max_units = max_units.max(20);
    if weighted_len(trimmed) <= max_units {
        return vec![trimmed.to_string()];
    }

    // First split into sentences keeping terminal punctuation attached.
    let sentences = split_preserving_delims(trimmed, is_sentence_delim);
    let mut chunks = Vec::new();
    let mut current = String::new();
    let mut current_units = 0usize;

    for sentence in sentences {
        let sentence = sentence.trim();
        if sentence.is_empty() {
            continue;
        }
        let s_units = weighted_len(sentence);

        if s_units > max_units {
            // Flush current buffer first, then subdivide long sentence on clause delimiters.
            if !current.is_empty() {
                chunks.push(std::mem::take(&mut current));
                current_units = 0;
            }
            for sub in split_long_sentence(sentence, max_units) {
                chunks.push(sub);
            }
            continue;
        }

        if current_units + s_units > max_units && !current.is_empty() {
            chunks.push(std::mem::take(&mut current));
            current_units = 0;
        }

        if !current.is_empty() && needs_space_between(&current, sentence) {
            current.push(' ');
        }
        current.push_str(sentence);
        current_units += s_units;
    }

    if !current.is_empty() {
        chunks.push(current);
    }

    chunks
}

fn split_long_sentence(sentence: &str, max_units: usize) -> Vec<String> {
    let clauses = split_preserving_delims(sentence, is_clause_delim);
    let mut out = Vec::new();
    let mut buf = String::new();
    let mut buf_units = 0usize;

    for clause in clauses {
        let clause = clause.trim();
        if clause.is_empty() {
            continue;
        }
        let c_units = weighted_len(clause);
        if c_units > max_units {
            if !buf.is_empty() {
                out.push(std::mem::take(&mut buf));
                buf_units = 0;
            }
            out.extend(hard_split(clause, max_units));
            continue;
        }

        if buf_units + c_units > max_units && !buf.is_empty() {
            out.push(std::mem::take(&mut buf));
            buf_units = 0;
        }
        if !buf.is_empty() && needs_space_between(&buf, clause) {
            buf.push(' ');
        }
        buf.push_str(clause);
        buf_units += c_units;
    }

    if !buf.is_empty() {
        out.push(buf);
    }
    out
}

fn hard_split(text: &str, max_units: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut buf = String::new();
    let mut units = 0usize;

    for ch in text.chars() {
        let w = char_weight(ch);
        if units + w > max_units && !buf.is_empty() {
            out.push(buf.trim().to_string());
            buf.clear();
            units = 0;
        }
        buf.push(ch);
        units += w;
    }
    if !buf.trim().is_empty() {
        out.push(buf.trim().to_string());
    }
    out
}

fn split_preserving_delims(text: &str, is_delim: fn(char) -> bool) -> Vec<String> {
    let mut parts = Vec::new();
    let mut start = 0usize;

    for (idx, ch) in text.char_indices() {
        if is_delim(ch) {
            let end = idx + ch.len_utf8();
            let piece = text[start..end].trim();
            if !piece.is_empty() {
                parts.push(piece.to_string());
            }
            start = end;
        }
    }
    if start < text.len() {
        let rest = text[start..].trim();
        if !rest.is_empty() {
            parts.push(rest.to_string());
        }
    }
    parts
}

fn is_sentence_delim(ch: char) -> bool {
    matches!(ch, '。' | '！' | '？' | '!' | '?' | '\n' | ';' | '；' | '.')
}

fn is_clause_delim(ch: char) -> bool {
    matches!(ch, '，' | '、' | ',' | '：' | ':' | '—')
}

fn char_weight(ch: char) -> usize {
    if ('\u{4e00}'..='\u{9fff}').contains(&ch)
        || ('\u{3040}'..='\u{30ff}').contains(&ch)
        || ('\u{ac00}'..='\u{d7af}').contains(&ch)
    {
        2
    } else {
        1
    }
}

fn weighted_len(s: &str) -> usize {
    s.chars().map(char_weight).sum()
}

fn needs_space_between(left: &str, right: &str) -> bool {
    let last_ascii = left.chars().last().is_some_and(|c| c.is_ascii());
    let first_ascii = right.chars().next().is_some_and(|c| c.is_ascii());
    last_ascii && first_ascii
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_keep_short_text_intact() {
        let chunks = chunk_text("Hello world! 你好世界。", 180);
        assert_eq!(chunks, vec!["Hello world! 你好世界。"]);
    }

    #[test]
    fn test_should_split_long_bilingual_text_at_sentence_boundaries() {
        let text = "第一句话讲的是苹果芯片上的机器学习推理优化。第二句话介绍如何用纯 Rust \
                    构建低延迟本地语音合成工具。Third sentence verifies English chunking works \
                    cleanly too!";
        let chunks = chunk_text(text, 60);
        assert!(chunks.len() >= 3);
        assert!(chunks[0].ends_with('。'));
        assert!(chunks[1].ends_with('。'));
    }
}
