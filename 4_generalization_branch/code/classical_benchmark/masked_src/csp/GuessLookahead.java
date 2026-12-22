package csp;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.BitSet;
import java.util.HashSet;
import java.util.List;
import java.util.Random;
import map.Map;

/** Samples the visible board's posterior to rank unconstrained guesses. */
public final class GuessLookahead {
    private static final int CANDIDATES = 8;
    private static final int ATTEMPTS = 256;
    private static final int TARGET_SAMPLES = 24;
    private static final int MIN_SAMPLES = 12;

    private final Random random;
    final boolean frontier;
    public long nanos;
    public int guesses, scored, changed;

    public GuessLookahead(long seed) {
        this(seed, false);
    }

    public GuessLookahead(long seed, boolean frontier) {
        random = new Random(seed);
        this.frontier = frontier;
    }

    BoardPosition choose(Map map, BoardPosition baseline) {
        return choose(map, baseline, null);
    }

    BoardPosition choose(Map map, BoardPosition baseline, List<BoardPosition> tied) {
        long start = System.nanoTime();
        guesses++;
        try {
            BoardPosition choice = sampleChoice(map, baseline, tied);
            if (choice != baseline) changed++;
            return choice;
        } finally {
            nanos += System.nanoTime() - start;
        }
    }

    private BoardPosition sampleChoice(Map map, BoardPosition baseline, List<BoardPosition> tied) {
        if (frontier && tied.size() < 2) return baseline;
        var eligible = frontier ? new HashSet<>(tied) : null;
        int width = map.columns();
        int height = map.rows();
        int count = width * height;
        int[] visible = new int[count];
        int[] covered = new int[count];
        int unknown = 0;
        List<Integer> candidates = new ArrayList<>();
        List<Integer> clues = new ArrayList<>();
        int defaultCell = -1;
        for (int cell = 0; cell < count; cell++) {
            int x = cell % width;
            int y = cell / width;
            BoardPosition position = BoardPosition.board[x][y];
            visible[cell] = map.look(x, y);
            if (position == baseline) defaultCell = cell;
            if (visible[cell] == Map.UNPROBED) {
                covered[unknown++] = cell;
                if (position != baseline && (frontier ? eligible.contains(position)
                        : position.getState() == BoardPosition.UNKNOWN))
                    candidates.add(cell);
            } else if (visible[cell] >= 0) {
                clues.add(cell);
            }
        }

        // Flood reveals may be visible before the CSP has processed their clues.
        if (!frontier) for (int clue : clues) {
            for (int cell : neighbors(clue, width, height)) {
                if (cell == defaultCell) return baseline;
                candidates.remove(Integer.valueOf(cell));
            }
        }
        int remaining = map.mines_minus_marks();
        if (candidates.isEmpty() || remaining < 0 || remaining > unknown)
            return baseline;
        int[] choices = new int[Math.min(CANDIDATES, candidates.size() + 1)];
        choices[0] = defaultCell;
        for (int i = 1; i < choices.length; i++) {
            int index = random.nextInt(candidates.size());
            choices[i] = candidates.get(index);
            candidates.set(index, candidates.get(candidates.size() - 1));
            candidates.remove(candidates.size() - 1);
        }

        int[][] adjacentClues = new int[clues.size()][];
        int[] needed = new int[clues.size()];
        for (int i = 0; i < clues.size(); i++) {
            int cell = clues.get(i);
            int[] adjacent = neighbors(cell, width, height);
            needed[i] = visible[cell];
            for (int neighbor : adjacent)
                if (visible[neighbor] == Map.MARKED) needed[i]--;
            adjacentClues[i] = Arrays.stream(adjacent)
                .filter(neighbor -> visible[neighbor] == Map.UNPROBED).toArray();
        }
        int[][] adjacentChoices = new int[choices.length][];
        int[][] safeCounts = new int[choices.length][];
        for (int i = 0; i < choices.length; i++)
            if (frontier) {
                adjacentChoices[i] = Arrays.stream(neighbors(choices[i], width, height))
                    .filter(cell -> visible[cell] == Map.UNPROBED).toArray();
                safeCounts[i] = safeCounts(choices[i], adjacentChoices[i], adjacentClues, needed);
            } else {
                adjacentChoices[i] = neighbors(choices[i], width, height);
            }

        int[] scores = new int[choices.length];
        boolean[] mines = new boolean[count];
        int samples = 0;
        for (int attempt = 0; attempt < ATTEMPTS && samples < TARGET_SAMPLES; attempt++) {
            for (int i = 0; i < remaining; i++) {
                int j = i + random.nextInt(unknown - i);
                int cell = covered[j];
                covered[j] = covered[i];
                covered[i] = cell;
                mines[cell] = true;
            }

            if (matchesClues(mines, adjacentClues, needed)) {
                samples++;
                for (int i = 0; i < choices.length; i++) {
                    if (mines[choices[i]]) continue;
                    if (frontier) {
                        int adjacentMines = 0;
                        for (int neighbor : adjacentChoices[i])
                            if (mines[neighbor]) adjacentMines++;
                        scores[i] += safeCounts[i][adjacentMines];
                        continue;
                    }
                    boolean zero = true;
                    for (int neighbor : adjacentChoices[i])
                        if (mines[neighbor] || visible[neighbor] == Map.MARKED) {
                            zero = false;
                            break;
                        }
                    // These cells have equal mine risk under the visible clues.
                    if (zero) scores[i]++;
                }
            }
            for (int i = 0; i < remaining; i++) mines[covered[i]] = false;
        }
        if (samples < MIN_SAMPLES) return baseline;

        scored++;
        int best = 0;
        for (int i = 1; i < scores.length; i++)
            if (scores[i] > scores[best]) best = i;
        return BoardPosition.board[choices[best] % width][choices[best] / width];
    }

    private static int[] safeCounts(int choice, int[] neighbors, int[][] clues, int[] needed) {
        BitSet fresh = new BitSet();
        for (int cell : neighbors) fresh.set(cell);
        BitSet[] safe = new BitSet[neighbors.length + 1];
        for (int i = 0; i < safe.length; i++) safe[i] = new BitSet();
        safe[0].or(fresh);
        for (int i = 0; i < clues.length; i++) {
            if (clues[i].length == 0) continue;
            BitSet known = new BitSet();
            for (int cell : clues[i]) if (cell != choice) known.set(cell);
            BitSet extra = (BitSet) fresh.clone();
            extra.andNot(known);
            BitSet outside = (BitSet) known.clone();
            outside.andNot(fresh);
            if (outside.isEmpty() && needed[i] > 0 && needed[i] < safe.length)
                safe[needed[i]].or(extra);
            if (extra.isEmpty() && needed[i] > 0 && needed[i] < safe.length)
                safe[needed[i]].or(outside);
        }
        return Arrays.stream(safe).mapToInt(BitSet::cardinality).toArray();
    }

    private static boolean matchesClues(boolean[] mines, int[][] adjacent, int[] needed) {
        for (int i = 0; i < needed.length; i++) {
            int found = 0;
            for (int cell : adjacent[i])
                if (mines[cell]) found++;
            if (found != needed[i]) return false;
        }
        return true;
    }

    private static int[] neighbors(int cell, int width, int height) {
        int x = cell % width;
        int y = cell / width;
        int[] result = new int[8];
        int length = 0;
        for (int yy = Math.max(0, y - 1); yy <= Math.min(height - 1, y + 1); yy++)
            for (int xx = Math.max(0, x - 1); xx <= Math.min(width - 1, x + 1); xx++)
                if (xx != x || yy != y) result[length++] = yy * width + xx;
        return Arrays.copyOf(result, length);
    }
}
