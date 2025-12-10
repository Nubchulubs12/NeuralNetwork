package org.example;

public class neuralNetwork {
    private double w1, w2, w3;
    private double w4, w5, w6;
    private double w7, w8, w9;
    private double w10, w11, w12;
    private double w13, w14, w15;
    private double b1, b2, b3;
    private double b4, b5, b6;

    private double learningRate = 0.01;
    public neuralNetwork() {
        java.util.Random rand = new java.util.Random();
        w1 = rand.nextDouble() * 2 - 1;
        w2 = rand.nextDouble() * 2 - 1;
        w3 = rand.nextDouble() * 2 - 1;
        w4 = rand.nextDouble() * 2 - 1;
        w5 = rand.nextDouble() * 2 - 1;
        w6 = rand.nextDouble() * 2 - 1;
        w7 = rand.nextDouble() * 2 - 1;
        w8 = rand.nextDouble() * 2 - 1;
        w9 = rand.nextDouble() * 2 - 1;
        w10 = rand.nextDouble() * 2 - 1;
        w11 = rand.nextDouble() * 2 - 1;
        w12 = rand.nextDouble() * 2 - 1;
        w13 = rand.nextDouble() * 2 - 1;
        w14 = rand.nextDouble() * 2 - 1;
        w15 = rand.nextDouble() * 2 - 1;
        b1 = rand.nextDouble() * 2 - 1;
        b2 = rand.nextDouble() * 2 - 1;
        b3 = rand.nextDouble() * 2 - 1;
        b4 = rand.nextDouble() * 2 - 1;
        b5 = rand.nextDouble() * 2 - 1;
        b6 = rand.nextDouble() * 2 - 1;
    }
    private double relu(double x)
    {
        return Math.max(0,x);
    }
    private double reluDeriv(double x)
    {
        return x > 0? 1.0 : 0;
    }
    private double[] softmax(double[] inputs) {
        double max = inputs[0];
        for (double val : inputs) {
            if (val > max) max = val;
        }
        double[] exp = new double[inputs.length];
        double sum = 0;
        for (int i = 0; i < inputs.length; i++)
        {
            exp[i] = Math.exp(inputs[i] - max);
            sum += exp[i];
        }
        for (int i = 0; i < inputs.length; i++)
        {
            exp[i] /= sum;
        }
        return exp;
    }
    public void trainMulti(double x1, double x2, double targetGreater, double targetEqual, double targetLess){
        double bh1 = x1 * w1 + x2 * w4 + b1;
        double bh2 = x1 * w2 + x2 * w5 + b2;
        double bh3 = x1 * w3 + x2 * w6 + b3;
        double h1 = relu(bh1);
        double h2 = relu(bh2);
        double h3 = relu(bh3);

        double rawG = h1 * w7  + h2 * w8  + h3 * w9  + b4;
        double rawE = h1 * w10 + h2 * w11 + h3 * w12 + b5;
        double rawL = h1 * w13 + h2 * w14 + h3 * w15 + b6;

        double[] outputs = softmax(new double[]{rawG, rawE, rawL});
        double outGreater = outputs[0];
        double outEqual = outputs[1];
        double outLess =outputs[2];

        double deltaG = outGreater - targetGreater;
        double deltaE = outEqual - targetEqual;
        double deltaL = outLess - targetLess;

        double h1Error = deltaG * w7  + deltaE * w10 + deltaL * w13;
        double h2Error = deltaG * w8  + deltaE * w11 + deltaL * w14;
        double h3Error = deltaG * w9  + deltaE * w12 + deltaL * w15;

        double h1Delta = h1Error * reluDeriv(bh1);
        double h2Delta = h2Error * reluDeriv(bh2);
        double h3Delta = h3Error * reluDeriv(bh3);
//greater neuron
        w7 -= learningRate * deltaG * h1;
        w8 -= learningRate * deltaG * h2;
        w9 -= learningRate * deltaG * h3;
        b4 -= learningRate * deltaG;
//equal neuron
        w10 -= learningRate * deltaE * h1;
        w11 -= learningRate * deltaE * h2;
        w12 -= learningRate * deltaE * h3;
        b5  -= learningRate * deltaE;
//less neuron
        w13 -= learningRate * deltaL * h1;
        w14 -= learningRate * deltaL * h2;
        w15 -= learningRate * deltaL * h3;
        b6  -= learningRate * deltaL;
        // Input - Hidden
        w1 -= learningRate * h1Delta * x1;
        w4 -= learningRate * h1Delta * x2;
        b1 -= learningRate * h1Delta;

        w2 -= learningRate * h2Delta * x1;
        w5 -= learningRate * h2Delta * x2;
        b2 -= learningRate * h2Delta;

        w3 -= learningRate * h3Delta * x1;
        w6 -= learningRate * h3Delta * x2;
        b3 -= learningRate * h3Delta;
    }
    public double[] predict3(double x1, double x2)
    {
        double h1 = relu(x1 * w1 + x2 * w4 + b1);
        double h2 = relu(x1 * w2 + x2 * w5 + b2);
        double h3 = relu(x1 * w3 + x2 * w6 + b3);

        double rawG = h1 * w7  + h2 * w8  + h3 * w9  + b4;
        double rawE   = h1 * w10 + h2 * w11 + h3 * w12 + b5;
        double rawL    = h1 * w13 + h2 * w14 + h3 * w15 + b6;
        return softmax(new double[]{rawG, rawE,rawL});
    }
    public double predict(double x1, double x2) {
        return predict3(x1, x2)[0];
    }
    public boolean predictBoolean(double x1, double x2){
        return predict(x1, x2) > 0.5;
        }
    public String classify(double x1, double x2)
    {
    double[] out = predict3(x1, x2);
    double g = out[0];
    double e = out[1];
    double l = out[2];
    int idx = 0;
    double max = g;
    if (e > max)
    {
        max = e;
        idx = 1;
    }
    if (l > max)
    {
        max = l;
        idx = 2;
    }
        String result = "";
        if (idx == 0) result = String.format("GREATER (x1 > x2) [%.1f%% confident]", g * 100);
        else if (idx == 1) result = String.format("EQUAL (x1 = x2) [%.1f%% confident]", e * 100);
        else result = String.format("LESS (x1 < x2) [%.1f%% confident]", l * 100);

        return result;
}
    // train on problem
    public void trainCompare(int epochs) {
        // training data
        for (int epoch = 0; epoch < epochs; epoch++) {
            double totalLoss = 0;
            for (int i = 0; i < 10; i++) {
                for (int j = 0; j < 10; j++) {
                    double x1 = i / 9.0;
                    double x2 = j / 9.0;
                    double tG, tE, tL;
//                    for a band in the grid/learning
                    double diff = Math.abs(x1 - x2);
                    double margin = 0.001;
                    if (diff < margin) {
                        tG = 0.0; tE = 1.0; tL = 0.0;
                    } else if (x1 > x2) {
                        tG = 1.0; tE = 0.0; tL = 0.0;
                    } else {
                        tG = 0.0; tE = 0.0; tL = 1.0;
                    }
//                    if (i > j) {
//                        tG = 1.0; tE = 0.0; tL = 0.0;
//                    } else if (i == j) {
//                        tG = 0.0; tE = 1.0; tL = 0.0;
//                    } else {
//                        tG = 0.0; tE = 0.0; tL = 1.0;
//                    }
                    double[] out = predict3(x1, x2);
                    double errG = tG - out[0];
                    double errE = tE - out[1];
                    double errL = tL - out[2];
                    totalLoss += errG * errG + errE * errE + errL * errL;
                    trainMulti(x1, x2, tG, tE, tL);
                }
            }
            // print progress every 1000 epochs
            if (epoch % 10000 == 0) {
                System.out.printf("Epoch %d - Loss: %.4f%n", epoch, totalLoss);
            }
        }
    }
    // test network
    public void test() {
        System.out.println("\nTesting x1 > x2 learning:");

        testCase(0.1, 0.2);
        testCase(0.3, 0.1);
        testCase(0.5, 0.5);
        testCase(0.9, 0.3);
        testCase(0.2, 0.8);
        testCase(0.2, 0.2);
        testCase(0.6, 0.6);
        testCase(0.7, 0.3);
        testCase(0.4, 0.8);
        testCase(0.5, 0.45);
        testCase(0.8, 0.75);
        testCase(0.3, 0.35);
        testCase(0.65, 0.7);
        System.out.println("\n========== Verifying Softmax ==========");
        double[] out = predict3(0.5, 0.3);
        double sum = out[0] + out[1] + out[2];
        System.out.printf("Outputs for (0.5, 0.3): [%.4f, %.4f, %.4f]%n", out[0], out[1], out[2]);
        System.out.printf("Sum: %.6f (should be 1.0) ✓%n", sum);
    }
    public double evaluateAccuracy() {
        int correct = 0;
        int total = 0;
        for (int i = 0; i < 10; i++) {
            for (int j = 0; j < 10; j++) {
                double x1 = i / 9.0;
                double x2 = j / 9.0;
                double tG, tE, tL;
                double diff = Math.abs(x1 - x2);
                double margin = 0.001;
                if (diff < margin) {
                    tG = 0.0; tE = 1.0; tL = 0.0;
                } else if (x1 > x2) {
                    tG = 1.0; tE = 0.0; tL = 0.0;
                } else {
                    tG = 0.0; tE = 0.0; tL = 1.0;
                }
                double[] out = predict3(x1, x2);
                int predicted;
                if (out[0] >= out[1] && out[0] >= out[2]) predicted = 0; // greater
                else if (out[1] >= out[0] && out[1] >= out[2]) predicted = 1; // equal
                else predicted = 2; // less
                int target;
                if (tG == 1.0) target = 0;
                else if (tE == 1.0) target = 1;
                else target = 2;

                if (predicted == target) correct++;
                total++;
            }
        }
        return correct / (double) total;
    }
    private void testCase(double x1, double x2) {
        double[] raw = predict3(x1, x2);
        String label = classify(x1, x2);
        double sum = raw[0] + raw[1] + raw[2];

        System.out.printf("(%.3f, %.3f) -> %-35s [%.3f, %.3f, %.3f] sum=%.3f%n",
                x1, x2, label, raw[0], raw[1], raw[2], sum);

    }
    public double scale(double value, double maxRange)
    {
        return Math.max(0, Math.min(1, value / maxRange));
    }
}
