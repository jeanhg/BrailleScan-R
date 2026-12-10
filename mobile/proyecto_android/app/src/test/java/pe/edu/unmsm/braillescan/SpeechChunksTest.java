package pe.edu.unmsm.braillescan;

import org.junit.Test;
import java.util.List;
import static org.junit.Assert.*;

public class SpeechChunksTest {
    private static void verify(String input, int limit) {
        List<String> parts = SpeechChunks.split(input, limit);
        assertEquals(input, String.join("", parts));
        for (String part : parts) {
            assertTrue(part.length() > 0 && part.length() <= limit);
            assertFalse(Character.isHighSurrogate(part.charAt(part.length()-1)));
            assertFalse(Character.isLowSurrogate(part.charAt(0)));
        }
    }
    @Test public void longText() {
        verify("¿Dónde está el árbol? El niño leyó el número 10.\n".repeat(500), 1800);
    }
    @Test public void noSpaces() { verify("á".repeat(5001), 1800); }
    @Test public void spacesAndNewlines() { verify(" \n\t".repeat(2000), 1800); }
    @Test public void unicodeAndBoundaries() {
        verify("abc😀⠁á".repeat(1000), 7);
        verify("😀😀😀", 2);
        verify("", 1800);
        verify("abc", 3);
        verify("a".repeat(1800) + "😀" + "b".repeat(1800), 1800);
    }
    @Test public void sentencePreference() {
        assertEquals("Hola amigo.", SpeechChunks.split("Hola amigo. Otra frase larga", 18).get(0));
    }
}
