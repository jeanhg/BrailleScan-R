package pe.edu.unmsm.braillescan;

import java.util.*;
import java.nio.FloatBuffer;

/** Portable FP32 YOLOv8 / spatial reconstruction, independent of Android and ORT. */
public final class BrailleCore {
    public static final int TILE = 512, SIZE = 768, WIDTH = 1536, STEP = 333, N = 12096, CHANNELS = 67;
    public static final int GRAY = 0xffe6e6e6;
    private BrailleCore() {}
    public static final class Cell {
        public final double x1,y1,x2,y2,score;
        public final int mask,view;
        public final SortedSet<Integer> alternatives = new TreeSet<>();
        public Cell(double x1,double y1,double x2,double y2,int mask,double score,int view) {
            this.x1=x1; this.y1=y1; this.x2=x2; this.y2=y2; this.mask=mask; this.score=score; this.view=view;
        }
    }
    public static double iou(Cell a, Cell b) {
        double i=Math.max(0,Math.min(a.x2,b.x2)-Math.max(a.x1,b.x1))*Math.max(0,Math.min(a.y2,b.y2)-Math.max(a.y1,b.y1));
        double u=(a.x2-a.x1)*(a.y2-a.y1)+(b.x2-b.x1)*(b.y2-b.y1)-i; return u>0?i/u:0;
    }
    public static int[] intervals(int n) {
        if(n<=TILE) return new int[]{0};
        ArrayList<Integer> a=new ArrayList<>();
        for(int i=0;i<=n-TILE;i+=STEP) a.add(i);
        if(a.get(a.size()-1)!=n-TILE) a.add(n-TILE);
        return a.stream().mapToInt(Integer::intValue).toArray();
    }
    // Raw YOLOv8 [1,67,12096], decoded xywh in 768px coordinates, class probabilities.
    public static List<Cell> decode(FloatBuffer b, int view) {
        if(b.remaining()!=CHANNELS*N) throw new IllegalArgumentException("Tensor YOLO inesperado.");
        int off=b.position(); List<Cell> proposals=new ArrayList<>();
        for(int i=0;i<N;i++){
            float conf=0; int mask=0;
            for(int c=0;c<63;c++){float p=b.get(off+(4+c)*N+i); if(p>conf){conf=p;mask=c+1;}}
            if(!(conf>.25f)) continue;
            double x=b.get(off+i),y=b.get(off+N+i),w=b.get(off+2*N+i),h=b.get(off+3*N+i);
            if(!Double.isFinite(x+y+w+h)||w<=0||h<=0)continue;
            proposals.add(new Cell(x-w/2,y-h/2,x+w/2,y+h/2,mask,conf,view));
        }
        proposals.sort(Comparator.comparingDouble((Cell c)->-c.score));
        List<Cell> keep=new ArrayList<>();
        for(Cell c:proposals){
            boolean hit=false;
            for(Cell k:keep) if(c.mask==k.mask&&iou(c,k)>.5){hit=true;break;}
            if(!hit){
                // NMS uses unclipped coordinates. Keep proposals unclipped until all suppressions complete.
                keep.add(c);
                if(keep.size()>=2000) break;
            }
        }
        List<Cell> out=new ArrayList<>();
        for(Cell c:keep){
            double a=clip(c.x1/1.5,TILE), d=clip(c.y1/1.5,TILE), e=clip(c.x2/1.5,TILE), f=clip(c.y2/1.5,TILE);
            if(a<e&&d<f)out.add(new Cell(a,d,e,f,c.mask,c.score,c.view));
        }
        return out;
    }
    private static double clip(double v,double max){return Math.max(0,Math.min(max,v));}
    public static Cell project(Cell c,int x,int y,int rw,int rh,int w,int h,boolean crop,int ox,int oy){
        if(c.x2<=ox||c.y2<=oy||c.x1>=ox+rw||c.y1>=oy+rh)return null;
        if(!crop&&((x>0&&c.x1-ox<=3)||(y>0&&c.y1-oy<=3)||(x+rw<w&&ox+rw-c.x2<=3)||(y+rh<h&&oy+rh-c.y2<=3)))return null;
        double a=clip(x+c.x1-ox,w)/w,b=clip(y+c.y1-oy,h)/h,d=clip(x+c.x2-ox,w)/w,e=clip(y+c.y2-oy,h)/h;
        return a<d&&b<e?new Cell(a,b,d,e,c.mask,c.score,c.view):null;
    }
    public static List<Cell> merge(List<Cell> cells){
        ArrayList<Cell> sorted=new ArrayList<>(cells);
        sorted.sort(Comparator.comparingDouble((Cell c)->-c.score).thenComparingInt(c->c.view).thenComparingInt(c->c.mask));
        ArrayList<Cell> kept=new ArrayList<>();
        for(Cell c:sorted){
            Cell hit=null;
            for(Cell k:kept)if(iou(c,k)>=.45){hit=k;break;}
            if(hit==null)kept.add(new Cell(c.x1,c.y1,c.x2,c.y2,c.mask,c.score,c.view));
            else if(c.mask!=hit.mask)hit.alternatives.add(c.mask);
        }
        return kept;
    }
    private static double med(double[] a){Arrays.sort(a);return a.length%2==1?a[a.length/2]:(a[a.length/2-1]+a[a.length/2])/2;}
    private static final class Point{
        final Cell c;final double x,y,w,h;
        Point(Cell c,int width,int height){this.c=c;x=(c.x1+c.x2)*width/2;y=(c.y1+c.y2)*height/2;w=(c.x2-c.x1)*width;h=(c.y2-c.y1)*height;}
    }
    public static List<List<Cell>> layout(List<Cell> cells,int width,int height){
        List<List<Cell>> out=new ArrayList<>();if(cells.isEmpty())return out;
        List<Point> pts=new ArrayList<>();for(Cell c:cells)pts.add(new Point(c,width,height));
        double mw=med(pts.stream().mapToDouble(p->p.w).toArray()),mh=med(pts.stream().mapToDouble(p->p.h).toArray());
        ArrayList<Double> slopes=new ArrayList<>();
        for(Point p:pts){Point best=null;for(Point q:pts){double dx=q.x-p.x;if(dx>=.7*mw&&dx<=2.8*mw&&Math.abs(q.y-p.y)<.35*mh&&(best==null||dx<best.x-p.x))best=q;}if(best!=null)slopes.add((best.y-p.y)/(best.x-p.x));}
        double s=slopes.isEmpty()?0:Math.max(-.25,Math.min(.25,med(slopes.stream().mapToDouble(v->v).toArray())));
        pts.sort(Comparator.comparingDouble((Point p)->p.y-s*p.x).thenComparingDouble(p->p.x));
        List<List<Point>> lines=new ArrayList<>();
        for(Point p:pts){double y=p.y-s*p.x,best=Double.POSITIVE_INFINITY;List<Point> chosen=null;
            for(List<Point> l:lines){double d=Math.abs(y-med(l.stream().mapToDouble(q->q.y-s*q.x).toArray()));if(d<best){best=d;chosen=l;}}
            if(chosen!=null&&best<=.45*mh)chosen.add(p);else{List<Point> l=new ArrayList<>();l.add(p);lines.add(l);}
        }
        lines.sort(Comparator.comparingDouble(l->med(l.stream().mapToDouble(p->p.y-s*p.x).toArray())));
        ArrayList<Double> gaps=new ArrayList<>();
        for(List<Point> l:lines){l.sort(Comparator.comparingDouble(p->p.x));for(int i=1;i<l.size();i++){double d=l.get(i).x-l.get(i-1).x;if(d>=.7*mw&&d<=2.6*mw)gaps.add(d);}}
        double pitch=gaps.isEmpty()?1.3*mw:med(gaps.stream().mapToDouble(v->v).toArray());
        for(List<Point> l:lines){ArrayList<Cell> row=new ArrayList<>();for(int i=0;i<l.size();i++){if(i>0&&l.get(i).x-l.get(i-1).x>1.55*pitch)row.add(null);row.add(l.get(i).c);}out.add(row);}
        return out;
    }
    public static String unicode(List<List<Cell>> rows){
        StringBuilder b=new StringBuilder();for(List<Cell> row:rows){if(b.length()>0)b.append('\n');for(Cell c:row)b.append(c==null?' ':(char)(0x2800+c.mask));}return b.toString();
    }
    public static int dm(String s){int n=0;for(char c:s.toCharArray())n|=1<<(c-'1');return n;}
    private static final Map<Integer,Character> BACK=new HashMap<>(), DIGITS=new HashMap<>();
    static {
        String letters="abcdefghijklmnopqrstuvwxyzñáéíóúü.,;:-()";
        String[] dots=("1 12 14 145 15 124 1245 125 24 245 13 123 134 1345 135 1234 12345 1235 234 2345 136 1236 2456 1346 13456 1356 12456 12356 2346 34 346 23456 1256 3 2 23 25 36 126 345").split(" ");
        for(int i=0;i<letters.length();i++){BACK.put(dm(dots[i]),letters.charAt(i));if(i<10)DIGITS.put(dm(dots[i]),"1234567890".charAt(i));}
    }
    public static final class Text {
        public final String value;public final List<String> warnings;
        Text(String value,List<String> warnings){this.value=value;this.warnings=warnings;}
    }
    public static Text decodeSpanish(List<List<Cell>> rows){
        StringBuilder b=new StringBuilder();List<String> warnings=new ArrayList<>();boolean cap=false,num=false,q=false,e=false,quote=false;
        for(int ri=0;ri<rows.size();ri++){
            if(ri>0&&b.length()>0&&b.charAt(b.length()-1)!=' '){b.append(' ');if(cap){warnings.add("Prefijo de mayúscula sin letra al fin de línea");b.append('�');}cap=false;num=false;}
            for(Cell c:rows.get(ri)){
                if(c==null){if(cap){warnings.add("Prefijo de mayúscula sin letra antes de espacio");b.append('�');}b.append(' ');cap=false;num=false;continue;}
                int m=c.mask;if(!c.alternatives.isEmpty())warnings.add("Máscaras alternativas: "+m+" / "+c.alternatives);
                if(m==dm("46")){if(cap){warnings.add("Prefijo de mayúscula repetido");b.append('�');}cap=true;num=false;continue;}
                if(m==dm("3456")){if(num||cap){warnings.add("Prefijo numérico ambiguo");b.append('�');}num=true;cap=false;continue;}
                if(num&&DIGITS.containsKey(m)){b.append(DIGITS.get(m));continue;}num=false;char ch;
                if(m==dm("26")){ch=q?'?':'¿';q=!q;}else if(m==dm("235")){ch=e?'!':'¡';e=!e;}
                else if(m==dm("236")){ch=quote?'»':'«';quote=!quote;warnings.add("Comilla ambigua");}
                else{ch=BACK.getOrDefault(m,'�');if(ch=='�')warnings.add("Máscara sin decodificación: "+m);}
                if(cap){if(!Character.isLetter(ch)){warnings.add("Mayúscula antes de signo");b.append('�');}ch=Character.toUpperCase(ch);cap=false;}b.append(ch);
            }
        }
        if(cap){warnings.add("Prefijo de mayúscula al final");b.append('�');}
        if(q||e||quote)warnings.add("Signos de apertura/cierre no emparejados");
        return new Text(b.toString(),warnings);
    }
    // Separable Lanczos-3, antialias on reductions, normalizes weights at borders.
    private static final class Kernel{int start;double[] coeff;}
    private static double sinc(double x){return Math.abs(x)<1e-12?1:Math.sin(Math.PI*x)/(Math.PI*x);}
    private static Kernel[] kernels(int a,int b){
        Kernel[] ks=new Kernel[b];double scale=(double)a/b,filter=Math.max(1,scale),support=3*filter;
        for(int j=0;j<b;j++){double c=(j+.5)*scale;int lo=Math.max(0,(int)(c-support+.5)),hi=Math.min(a,(int)(c+support+.5));Kernel k=new Kernel();k.start=lo;k.coeff=new double[hi-lo];double sum=0;
            for(int i=lo;i<hi;i++){double t=(i-c+.5)/filter;double v=Math.abs(t)<3?sinc(t)*sinc(t/3):0;k.coeff[i-lo]=v;sum+=v;}
            for(int i=0;i<k.coeff.length;i++)k.coeff[i]/=sum;ks[j]=k;}
        return ks;
    }
    private static int rgb(double r,double g,double b){return 0xff000000|((int)clip(Math.floor(r+.5),255)<<16)|((int)clip(Math.floor(g+.5),255)<<8)|(int)clip(Math.floor(b+.5),255);}
    public static int[] lanczos(int[] src,int w,int h,int nw,int nh){
        if(w==nw&&h==nh)return src;
        int[] tmp=src;
        if(w!=nw){tmp=new int[nw*h];Kernel[] ks=kernels(w,nw);
            for(int y=0;y<h;y++)for(int x=0;x<nw;x++){Kernel k=ks[x];double r=0,g=0,b=0;for(int i=0;i<k.coeff.length;i++){int p=src[y*w+k.start+i];double f=k.coeff[i];r+=((p>>16)&255)*f;g+=((p>>8)&255)*f;b+=(p&255)*f;}tmp[y*nw+x]=rgb(r,g,b);}}
        if(h==nh)return tmp;int[] dst=new int[nw*nh];Kernel[] ks=kernels(h,nh);
        for(int y=0;y<nh;y++){Kernel k=ks[y];for(int x=0;x<nw;x++){double r=0,g=0,b=0;for(int i=0;i<k.coeff.length;i++){int p=tmp[(k.start+i)*nw+x];double f=k.coeff[i];r+=((p>>16)&255)*f;g+=((p>>8)&255)*f;b+=(p&255)*f;}dst[y*nw+x]=rgb(r,g,b);}}
        return dst;
    }
    // OpenCV INTER_LINEAR geometry (half-pixel), rounded RGB bytes then /255.
    public static void tensor(int[] tile,FloatBuffer buf){
        if(tile.length!=TILE*TILE||buf.capacity()!=3*SIZE*SIZE)throw new IllegalArgumentException("Entrada inválida.");
        int area=SIZE*SIZE;
        for(int y=0;y<SIZE;y++){
            double sy=(y+.5)*TILE/SIZE-.5;int y0=(int)Math.floor(sy),y1=y0+1;double fy=sy-y0;y0=Math.max(0,Math.min(TILE-1,y0));y1=Math.max(0,Math.min(TILE-1,y1));
            for(int x=0;x<SIZE;x++){double sx=(x+.5)*TILE/SIZE-.5;int x0=(int)Math.floor(sx),x1=x0+1;double fx=sx-x0;x0=Math.max(0,Math.min(TILE-1,x0));x1=Math.max(0,Math.min(TILE-1,x1));
                int a=tile[y0*TILE+x0],b=tile[y0*TILE+x1],c=tile[y1*TILE+x0],d=tile[y1*TILE+x1],idx=y*SIZE+x;
                for(int ch=0;ch<3;ch++){int shift=16-8*ch;double v=((a>>shift)&255)*(1-fx)*(1-fy)+((b>>shift)&255)*fx*(1-fy)+((c>>shift)&255)*(1-fx)*fy+((d>>shift)&255)*fx*fy;buf.put(ch*area+idx,(float)(Math.floor(v+.5)/255.0));}
            }
        }buf.position(0);
    }
}
