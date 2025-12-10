package org.example;
import java.util.Scanner;

public class Main {
    public static void main(String[] args) {
        neuralNetwork nn = new neuralNetwork();
        System.out.println("Training neural network to learn x1 ? x2. ");
        nn.trainCompare(100000);


        nn.test();
        double acc = nn.evaluateAccuracy();
        System.out.printf("Final accuracy on 10x10 grid: %.2f%%%n", acc * 100);
        AsciiVisualizer.printGrid(nn);
        Scanner scanner = new Scanner(System.in);
        System.out.println("Interactive mode (x1 ? x2)");
        System.out.println("Enter any numbers (type q to quit.)");
        double maxRange = 10.0;
        while (true)
        {
            System.out.println("\nFirst input (x1) or `q` to quit");
            String line1 = scanner.nextLine().trim();
            if (line1.equalsIgnoreCase("q"))
            {
                System.out.println("Goodbye");
                break;
            }
            System.out.print("Second input (x2): ");
            String line2 = scanner.nextLine().trim();
            double x1,x2;
            try {
                x1 = Double.parseDouble(line1);
                x2 = Double.parseDouble(line2);
            }catch (NumberFormatException e)
            {
                System.out.println("Please enter valid numbers (ex: 0.1, 0.0)");
                continue;
            }
            double x1Scaled = nn.scale(x1, maxRange);
            double x2Scaled = nn.scale(x2, maxRange);
            double[] out = nn.predict3(x1Scaled,x2Scaled);
            String label = nn.classify(x1Scaled, x2Scaled);
            System.out.printf("Input (%.3f, %.3f) scaled -> (%.3f, %.3f)\n",
                    x1, x2, x1Scaled, x2Scaled);
            System.out.printf("Outputs -> greater: %.4f, equal: %.4f, less: %.4f%n",
                    out[0], out[1], out[2]);
            System.out.printf("Decision -> %s%n",
                    label);
        }
        scanner.close();
    }
}