package pe.edu.unmsm.braillescan;

import java.util.*;

/** Reader-only decoder; legacy experimental evaluation remains in BrailleCore. */
public final class ReaderSpanish {
    private ReaderSpanish() {}
    public static final String UNKNOWN = "[?]";
    private static final Map<Integer,Character> letters = new HashMap<>(), digits = new HashMap<>(), punctuation = new HashMap<>();
    private static int m(String dots){ return BrailleCore.dm(dots); }
    private static final int CAP=m("46"), NUM=m("3456"), Q=m("26"), EX=m("235"), QUOTE=m("236");
    static {
        String alphabet="abcdefghijklmnopqrstuvwxyzñáéíóúü";
        String[] dots="1 12 14 145 15 124 1245 125 24 245 13 123 134 1345 135 1234 12345 1235 234 2345 136 1236 2456 1346 13456 1356 12456 12356 2346 34 346 23456 1256".split(" ");
        for(int i=0;i<dots.length;i++){
            letters.put(m(dots[i]),alphabet.charAt(i));
            if(i<10)digits.put(m(dots[i]),"1234567890".charAt(i));
        }
        String[] pd={"3","2","23","25","36","126","345"};
        String pc=".,;:-()";
        for(int i=0;i<pd.length;i++)punctuation.put(m(pd[i]),pc.charAt(i));
    }
    private static boolean word(int c){ return letters.containsKey(c)||c==CAP||c==NUM; }
    private static void unknown(StringBuilder b,List<String> warnings,String detail){
        b.append(UNKNOWN); warnings.add(detail);
    }
    private static void trimSpaces(StringBuilder b){
        while(b.length()>0&&b.charAt(b.length()-1)==' ')b.setLength(b.length()-1);
    }
    private static boolean isClosing(char c){return ".,;:?!»)’".indexOf(c)>=0;}
    private static boolean isOpening(char c){return "¿¡«(‘".indexOf(c)>=0;}
    private static void sign(StringBuilder b,char c){
        if(isClosing(c))trimSpaces(b);
        b.append(c);
    }
    public static BrailleCore.Text decode(List<List<BrailleCore.Cell>> rows){
        List<Integer> stream=new ArrayList<>(); List<String> warnings=new ArrayList<>();
        for(List<BrailleCore.Cell> row:rows){
            if(!stream.isEmpty())stream.add(-1);
            for(BrailleCore.Cell c:row){
                stream.add(c==null?0:c.mask);
                if(c!=null&&!c.alternatives.isEmpty())warnings.add("Celda con alternativas: "+c.mask);
            }
        }
        StringBuilder b=new StringBuilder();
        int cap=0; boolean upperWord=false, numeric=false, needsDigit=false, q=false,e=false,quote=false,inner=false;
        for(int i=0;i<stream.size();i++){
            int x=stream.get(i), next=i+1<stream.size()?stream.get(i+1):-1;
            if(x<=0){
                if(cap>0)unknown(b,warnings,"Mayúscula sin letra");
                if(needsDigit)unknown(b,warnings,"Número sin cifras");
                cap=0;upperWord=false;numeric=false;needsDigit=false;
                if(x==-1){trimSpaces(b);if(b.length()>0&&b.charAt(b.length()-1)!='\n')b.append('\n');}
                else if(b.length()>0&&!Character.isWhitespace(b.charAt(b.length()-1))&&!isOpening(b.charAt(b.length()-1)))b.append(' ');
                continue;
            }
            if(x==CAP){
                if(needsDigit){unknown(b,warnings,"Número sin cifras");needsDigit=false;}
                numeric=false;
                if(cap==2){unknown(b,warnings,"Prefijo de mayúscula no resuelto");cap=0;}
                cap++;continue;
            }
            if(x==NUM){
                if(cap>0||needsDigit)unknown(b,warnings,"Prefijo numérico no resuelto");
                cap=0;upperWord=false;numeric=true;needsDigit=true;continue;
            }
            if(numeric&&digits.containsKey(x)){b.append(digits.get(x));needsDigit=false;continue;}
            if(numeric&&!needsDigit&&(x==m("2")||x==m("3"))&&digits.containsKey(next)){
                sign(b,punctuation.get(x));continue;
            }
            if(needsDigit){unknown(b,warnings,"Número sin cifras");needsDigit=false;}
            numeric=false;
            Character letter=letters.get(x);
            if(letter!=null){
                if(cap==2)upperWord=true;
                b.append(cap>0||upperWord?Character.toUpperCase(letter):letter);
                cap=0;continue;
            }
            if(cap>0){unknown(b,warnings,"Prefijo de mayúscula antes de un signo");cap=0;}
            upperWord=false;
            if(x==Q||x==EX||x==QUOTE||(x==m("6")&&next==QUOTE)){
                boolean in=x==m("6");
                if(in)i++;
                boolean opened=in?inner:x==Q?q:x==EX?e:quote;
                // Same cell opens/closes. Prefer its paired state; when there
                // was no opener, a trailing sign after a word is a closing sign.
                boolean afterWord=b.length()>0&&Character.isLetterOrDigit(b.charAt(b.length()-1));
                int following=i+1<stream.size()?stream.get(i+1):-1;
                boolean close=opened||(afterWord&&!word(following));
                if(!opened&&close)warnings.add("Signo de cierre sin apertura");
                char c=in?(close?'’':'‘'):x==Q?(close?'?':'¿'):x==EX?(close?'!':'¡'):(close?'»':'«');
                sign(b,c);
                if(in)inner=!close;else if(x==Q)q=!close;else if(x==EX)e=!close;else quote=!close;
                continue;
            }
            // The two adjacent hyphens are the Spanish dialogue dash.
            if(x==m("36")&&next==x){b.append('—');i++;continue;}
            Character p=punctuation.get(x);
            if(p!=null)sign(b,p);
            else unknown(b,warnings,"Celda no interpretada: "+x);
        }
        if(cap>0)unknown(b,warnings,"Mayúscula sin letra");
        if(needsDigit)unknown(b,warnings,"Número sin cifras");
        if(q||e||quote||inner)warnings.add("Signo de apertura sin cierre");
        trimSpaces(b);
        return new BrailleCore.Text(b.toString(),warnings);
    }
}
