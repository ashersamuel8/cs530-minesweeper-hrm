package map;

import java.io.OutputStream;
import java.io.PrintStream;
import java.util.Arrays;

/**
 * Times the original PGMS strategies (unmodified bytecode from pgms.jar in third_party/PGMS-CSPStrategy.tar.gz) game by game.
 * Usage: java -cp bench:PGMS-CSPStrategy/pgms.jar map.Bench   (';' instead of ':' on Windows) STRATEGY COLUMNS ROWS MINES GAMES WARMUP_GAMES
 * Standard rules (first probe cannot hit a mine), as in the paper's "standard rules" results.
 * Prints one summary line of key=value pairs.
 */
public class Bench {

    /** Wraps the real board and counts probes; every call is delegated unchanged. */
    static final class CountingMap implements Map {
        final MineMap m;
        int probes = 0;

        CountingMap(MineMap m) { this.m = m; }
        public boolean won() { return m.won(); }
        public boolean done() { return m.done(); }
        public int probe(int x, int y) { probes++; return m.probe(x, y); }
        public int look(int x, int y) { return m.look(x, y); }
        public int mark(int x, int y) { return m.mark(x, y); }
        public int unmark(int x, int y) { return m.unmark(x, y); }
        public int mines_minus_marks() { return m.mines_minus_marks(); }
        public int rows() { return m.rows(); }
        public int columns() { return m.columns(); }
        public void display() { m.display(); }
        public int pick(int n) { return m.pick(n); }
    }

    public static void main(String[] a) throws Exception {
        String strategy = a[0];
        int columns = Integer.parseInt(a[1]), rows = Integer.parseInt(a[2]), mines = Integer.parseInt(a[3]);
        int games = Integer.parseInt(a[4]), warmup = Integer.parseInt(a[5]);
        Strategy s = (Strategy) Class.forName(strategy).getDeclaredConstructor().newInstance();
        PrintStream out = System.out;
        System.setOut(new PrintStream(OutputStream.nullOutputStream()));   // silence the strategies' game logs

        for (int g = 0; g < warmup; g++)                                   // let the JIT compiler warm up
            play(s, new CountingMap(new MineMap(mines, rows, columns, true)));

        long[] ns = new long[games];
        int wins = 0;
        long probes = 0;
        for (int g = 0; g < games; g++) {
            CountingMap m = new CountingMap(new MineMap(mines, rows, columns, true));
            long t0 = System.nanoTime();
            play(s, m);
            ns[g] = System.nanoTime() - t0;
            if (m.won()) wins++;
            probes += m.probes;
        }
        long total = 0;
        for (long t : ns) total += t;
        long[] sorted = ns.clone();
        Arrays.sort(sorted);
        out.printf("strategy=%s board=%dx%d/%d games=%d wins=%d win_rate=%.4f mean_ms=%.4f median_ms=%.4f "
                   + "p99_ms=%.3f max_ms=%.3f probes_per_game=%.2f games_per_s=%.1f%n",
                   strategy, columns, rows, mines, games, wins, wins / (double) games, total / 1e6 / games,
                   sorted[games / 2] / 1e6, sorted[Math.min(games - 1, (int) (games * 0.99))] / 1e6,
                   sorted[games - 1] / 1e6, probes / (double) games, games / (total / 1e9));
    }

    static void play(Strategy s, Map m) {
        try {
            s.play(m);
        } catch (Exception e) {                                            // a crash counts as a loss, like PGMS
            e.printStackTrace();
        }
    }
}
