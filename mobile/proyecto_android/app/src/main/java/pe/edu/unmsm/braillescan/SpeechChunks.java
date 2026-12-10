package pe.edu.unmsm.braillescan;

import java.util.ArrayList;
import java.util.List;

/** Lossless splitting of text into bounded utterances for local text-to-speech. */
public final class SpeechChunks {
    private SpeechChunks() {}

    public static List<String> split(String text, int maxChars) {
        if (maxChars < 2) throw new IllegalArgumentException("maxChars must be >= 2");
        List<String> parts = new ArrayList<>();
        int start = 0;
        while (start < text.length()) {
            int end = start + Math.min(maxChars, text.length() - start);
            if (end < text.length()) {
                if (Character.isHighSurrogate(text.charAt(end - 1))
                        && Character.isLowSurrogate(text.charAt(end))) end--;
                int sentence = -1;
                int word = -1;
                int threshold = start + Math.max(1, (end - start) / 2);
                for (int i = end; i > threshold; i--) {
                    char c = text.charAt(i - 1);
                    if (c == '\n' || c == '\r' ||
                            ((c == '.' || c == '!' || c == '?') &&
                            (i == text.length() || Character.isWhitespace(text.charAt(i))))) {
                        sentence = i;
                        break;
                    }
                    if (word < 0 && Character.isWhitespace(c)) word = i;
                }
                if (sentence > start) end = sentence;
                else if (word > start) end = word;
            }
            if (end <= start) throw new IllegalStateException("No progress");
            parts.add(text.substring(start, end));
            start = end;
        }
        return parts;
    }
}
