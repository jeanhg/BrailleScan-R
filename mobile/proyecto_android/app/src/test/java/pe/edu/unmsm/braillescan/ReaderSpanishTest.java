package pe.edu.unmsm.braillescan;
import org.junit.Test;
import static org.junit.Assert.*;
import java.util.*;
public class ReaderSpanishTest {
    static List<BrailleCore.Cell> row(String tokens) {
        List<BrailleCore.Cell> cells=new ArrayList<>();
        for(String t:tokens.split(" ")){
            cells.add(t.equals("_")?null:new BrailleCore.Cell(0,0,1,1,BrailleCore.dm(t),.99,0));
        }
        return cells;
    }
    static BrailleCore.Text decode(String... rows){
        List<List<BrailleCore.Cell>> result=new ArrayList<>();
        for(String r:rows)result.add(row(r));
        return ReaderSpanish.decode(result);
    }
    @Test public void punctuation(){
        assertEquals("Hola, ¿qué tal? ¡Sí!",decode("46 125 135 123 1 _ 2 _ 26 12345 136 2346 _ 2345 1 123 _ 26 _ 235 46 234 34 235").value);
        assertEquals("a; b: (c)...",decode("1 23 _ 12 25 _ 126 14 345 3 3 3").value);
        assertEquals("«a» ‘b’ — c",decode("236 1 236 _ 6 236 12 6 236 _ 36 36 _ 14").value);
    }
    @Test public void numbersAndCapitals(){
        assertEquals("ONCE 1.234,50. Ñ",decode("46 46 135 1345 14 15 _ 3456 1 3 12 14 145 2 15 245 3 _ 46 12456").value);
        assertEquals("árbol, útil; pingüino",decode("12356 1235 12 135 123 2 _ 23456 2345 24 123 23 _ 1234 24 1345 1245 1256 24 1345 135").value);
    }
    @Test public void unknownAndMissingSigns(){
        assertEquals("a[?]b[?]",decode("1 123456 12 46").value);
        assertEquals("[?]",decode("3456").value);
        assertEquals("a?",decode("1 26").value);
        assertFalse(decode("1 123456").value.contains("\uFFFD"));
        assertTrue(decode("1 123456").warnings.size()>0);
    }
    @Test public void multiline(){
        assertEquals("¿a\nb?",decode("26 1","12 26").value);
        assertEquals("a\nb",decode("1","12").value);
    }
}
