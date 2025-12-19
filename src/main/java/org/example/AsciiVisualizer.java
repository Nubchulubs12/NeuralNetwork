package org.example;

public class AsciiVisualizer {
    public static void printGrid(FlexibleNN nn) {
        int steps = 50;

        System.out.println("ASCII classification map (based on max of [greater, equal, less])");
        System.out.println("'/': x1 > x2   '=': x1 == x2   '#': x1 < x2\n");
        System.out.println("(top is y=1.0, bottom is y=0.0; left x=0.0, right x=1.0)");

        for (int row = steps; row >= 0; row--) {
            double y = row / (double) steps;  // x2
            System.out.printf("y=%.2f ", y);

            for (int col = 0; col <= steps; col++) {
                double x = col / (double) steps;  // x1

                double[] out = nn.forward(new double[]{x, y});
                double g = out[0];
                double e = out[1];
                double l = out[2];

                char c;
                if (g >= e && g >= l) {
                    c = '/';
                } else if (e >= g && e >= l) {
                    c = '=';
                } else {
                    c = '#';
                }

                System.out.print(c);
            }
            System.out.println();
        }

        System.out.println("      x=0.00                  ...                  x=1.00");
    }

    public static void printAsciiAllOutputs(FlexibleNN nn) {
        System.out.println("ASCII map for GREATER (output 0)");
        printAsciiForOutput(nn, 0);

        System.out.println("\nASCII map for EQUAL (output 1)");
        printAsciiForOutput(nn, 1);

        System.out.println("\nASCII map for LESS (output 2)");
        printAsciiForOutput(nn, 2);
    }

    private static void printAsciiForOutput(FlexibleNN nn, int outputIndex) {  // ← CHANGED: neuralNetwork to FlexibleNN
        int steps = 50;

        System.out.println("(top is y=1.0, bottom is y=0.0; left x=0.0, right x=1.0)");
        System.out.println("# = HIGH (>= 0.5), . = LOW");

        for (int row = steps; row >= 0; row--) {
            double y = row / (double) steps;
            System.out.printf("y=%.2f ", y);

            for (int col = 0; col <= steps; col++) {
                double x = col / (double) steps;

                double[] out = nn.forward(new double[]{x, y});  // ← CHANGED: use forward instead of predict3
                double value = out[outputIndex];
                char c = value >= 0.5 ? '#' : '.';
                System.out.print(c);
            }
            System.out.println();
        }

        System.out.println("      x=0.00                  ...                  x=1.00");
    }
}