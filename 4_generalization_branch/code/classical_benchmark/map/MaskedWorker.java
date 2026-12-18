package map;

import java.io.*;
import java.util.*;
import csp.CSPStrategy;
import csp.GuessLookahead;

/** Replays explicit masked boards. Solver receives only the Map interface.
 * Protocol: width TAB height TAB opening TAB seed TAB maskbits TAB minebits.
 * One persistent JVM per worker; the Python parent enforces hard timeouts.
 */
public final class MaskedWorker {
    public static final class Board implements Map {
        final int w, h, totalMines;
        final boolean[] mask, mines, opened, marked;
        final int[] counts;
        final Random rng;
        int remainingSafe, marks, probes, invalidActions;
        boolean lost;

        Board(int w, int h, int opening, long seed, String maskbits, String minebits) {
            this.w = w; this.h = h; rng = new Random(seed);
            int n = w * h;
            if (maskbits.length() != n || minebits.length() != n) throw new IllegalArgumentException("length");
            mask = new boolean[n]; mines = new boolean[n]; opened = new boolean[n]; marked = new boolean[n];
            counts = new int[n];
            int m = 0;
            for (int i = 0; i < n; i++) {
                mask[i] = maskbits.charAt(i) == '1'; mines[i] = minebits.charAt(i) == '1';
                if (mines[i] && !mask[i]) throw new IllegalArgumentException("mine outside mask");
                if (mines[i]) m++;
                if (mask[i] && !mines[i]) remainingSafe++;
            }
            if (opening < 0 || opening >= n || !mask[opening] || mines[opening])
                throw new IllegalArgumentException("unsafe opening");
            totalMines = m;
            for (int i = 0; i < n; i++) if (mask[i]) {
                int x = i % w, y = i / w;
                for (int yy = Math.max(0,y-1); yy <= Math.min(h-1,y+1); yy++)
                    for (int xx = Math.max(0,x-1); xx <= Math.min(w-1,x+1); xx++)
                        if ((xx != x || yy != y) && mines[yy*w+xx]) counts[i]++;
            }
        }
        int index(int x, int y) { return x < 0 || y < 0 || x >= w || y >= h ? -1 : y*w+x; }
        public boolean won() { return !lost && remainingSafe == 0; }
        public boolean done() { return lost || won(); }
        public int look(int x, int y) {
            int i = index(x,y);
            if (i < 0 || !mask[i]) return OUT_OF_BOUNDS;
            if (marked[i]) return MARKED;
            return opened[i] ? (mines[i] ? BOOM : counts[i]) : UNPROBED;
        }
        public int probe(int x, int y) {
            int i = index(x,y);
            if (i < 0 || !mask[i]) { invalidActions++; throw new IllegalStateException("probe absent cell"); }
            if (done() || marked[i] || opened[i]) return look(x,y);
            probes++;
            if (mines[i]) { opened[i] = true; lost = true; return BOOM; }
            ArrayDeque<Integer> queue = new ArrayDeque<>(); queue.add(i);
            while (!queue.isEmpty()) {
                int j = queue.removeFirst();
                if (opened[j] || marked[j] || !mask[j] || mines[j]) continue;
                opened[j] = true; remainingSafe--;
                if (counts[j] == 0) {
                    int xx = j % w, yy = j / w;
                    for (int y2 = Math.max(0,yy-1); y2 <= Math.min(h-1,yy+1); y2++)
                        for (int x2 = Math.max(0,xx-1); x2 <= Math.min(w-1,xx+1); x2++) {
                            int k = y2*w+x2;
                            if (mask[k] && !opened[k] && !marked[k] && !mines[k]) queue.add(k);
                        }
                }
            }
            return counts[i];
        }
        public int mark(int x, int y) {
            int i = index(x,y);
            if (i < 0 || !mask[i]) { invalidActions++; throw new IllegalStateException("mark absent cell"); }
            if (!done() && !opened[i] && !marked[i]) { marked[i] = true; marks++; }
            return look(x,y);
        }
        public int unmark(int x, int y) {
            int i = index(x,y);
            if (i < 0 || !mask[i]) { invalidActions++; throw new IllegalStateException("unmark absent cell"); }
            if (!done() && marked[i]) { marked[i] = false; marks--; }
            return look(x,y);
        }
        public int mines_minus_marks() { return totalMines - marks; }
        public int rows() { return h; }
        public int columns() { return w; }
        public int pick(int n) { return rng.nextInt(n); }
        public void display() { }
    }

    public static void main(String[] args) throws Exception {
        boolean inspect = args.length > 0 && args[0].equals("inspect");
        boolean frontier = args.length > 0 && args[0].equals("frontier");
        boolean experimental = frontier || args.length > 0 && args[0].equals("lookahead");
        boolean auditing = args.length > 0 && args[0].equals("audit");
        PrintStream output = System.out;
        System.setOut(new PrintStream(OutputStream.nullOutputStream()));
        BufferedReader input = new BufferedReader(new InputStreamReader(System.in));
        // Explicit handshake lets the parent exclude JVM startup from game deadlines.
        output.println("READY"); output.flush();
        String line;
        while ((line = input.readLine()) != null) {
            long start = System.nanoTime();
            try {
                String[] a = line.split("\t");
                int w = Integer.parseInt(a[0]), h = Integer.parseInt(a[1]), opening = Integer.parseInt(a[2]);
                Board board = new Board(w,h,opening,Long.parseLong(a[3]),a[4],a[5]);
                if (inspect) {
                    board.probe(opening % w, opening / w);
                    if (a.length > 6 && !a[6].isEmpty()) {
                        for (String token : a[6].split(",")) {
                            int action = Integer.parseInt(token);
                            board.probe(action % w, action / w);
                        }
                    }
                    StringJoiner clues = new StringJoiner(","); StringBuilder revealed = new StringBuilder();
                    for (int i=0; i<w*h; i++) {
                        clues.add(Integer.toString(board.mask[i] ? (board.mines[i] ? -1 : board.counts[i]) : -4));
                        revealed.append(board.opened[i] ? '1' : '0');
                    }
                    output.println(clues + "\t" + revealed + "\t" +
                        (board.won() ? "win" : board.lost ? "mine_loss" : "active"));
                } else {
                    GuessLookahead lookahead = experimental
                        ? new GuessLookahead(Long.parseLong(a[3]), frontier) : null;
                    CSPStrategy.GuessAudit audit = auditing ? new CSPStrategy.GuessAudit() : null;
                    CSPStrategy solver = auditing ? new CSPStrategy(null, audit)
                        : experimental ? new CSPStrategy(lookahead) : new CSPStrategy();
                    solver.play(board, opening % w, opening / w);
                    String status = board.won() ? "win" : board.lost ? "mine_loss" : "error";
                    output.printf(Locale.ROOT,"%s\t%.9f\t%d\t%d\t%d", status,
                        (System.nanoTime()-start)/1e9,board.probes,board.invalidActions,board.remainingSafe);
                    if (experimental)
                        output.printf(Locale.ROOT,"\t%d\t%d\t%d\t%d", lookahead.nanos,
                            lookahead.guesses,lookahead.scored,lookahead.changed);
                    if (auditing)
                        output.printf(Locale.ROOT,"\t%s\t%d\t%d\t%d\t%b\t%b", audit.lossKind,
                            audit.constrainedGuesses, audit.withAlternative, audit.withTie,
                            audit.fatalAlternative, audit.fatalTie);
                    output.println();
                }
            } catch (Throwable e) {
                String message = e.getClass().getSimpleName() + ": " + e.getMessage();
                output.println("error\t0\t0\t0\t-1\t" + message.replace('\t',' ').replace('\n',' '));
            }
            output.flush();
        }
    }
}
