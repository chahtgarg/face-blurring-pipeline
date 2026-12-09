package org.faceblur.day11;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import java.nio.FloatBuffer;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.dnn.Dnn;

/** CPU adapter for the exact buffalo_sc SCRFD-500MF research checkpoint. */
final class ScrfdProbeDetector implements VideoProbe.FrameDetector {
    private static final int SIDE = 640;
    private static final String[] SCORES = {"443", "468", "493"};
    private static final String[] BOXES = {"446", "471", "496"};
    private static final int[] STRIDES = {8, 16, 32};
    private static final Set<String> OUTPUTS = Set.of("443", "468", "493", "446", "471", "496");
    private static final long[] SHAPE = {1, 3, SIDE, SIDE};
    private final OrtEnvironment environment = OrtEnvironment.getEnvironment();
    private final OrtSession session;
    private final float threshold;
    private final Mat padded = new Mat(SIDE, SIDE, CvType.CV_8UC3, Scalar.all(0));
    private final float[] input = new float[3 * SIDE * SIDE];

    ScrfdProbeDetector(String path, float threshold) throws OrtException {
        this.threshold = threshold;
        try (OrtSession.SessionOptions options = new OrtSession.SessionOptions()) {
            options.setIntraOpNumThreads(1);
            options.setInterOpNumThreads(1);
            session = environment.createSession(path, options);
        } catch (OrtException | RuntimeException failure) {
            padded.release();
            throw failure;
        }
    }

    @Override
    public int detect(Mat image, Mat faces) throws OrtException {
        if (image.cols() != SIDE || image.rows() > SIDE) {
            throw new IllegalArgumentException("SCRFD expects 640-wide content within its square canvas.");
        }
        Mat content = padded.submat(0, image.rows(), 0, image.cols());
        try {
            image.copyTo(content);
        } finally {
            content.release();
        }
        Mat blob = Dnn.blobFromImage(padded, 1 / 128.0, new Size(SIDE, SIDE),
                Scalar.all(127.5), true, false);
        try {
            blob.get(new int[] {0, 0, 0, 0}, input);
        } finally {
            blob.release();
        }
        List<Box> boxes = new ArrayList<>();
        try (OnnxTensor tensor = OnnxTensor.createTensor(environment, FloatBuffer.wrap(input), SHAPE);
             OrtSession.Result result = session.run(Map.of("input.1", tensor), OUTPUTS)) {
            for (int i = 0; i < STRIDES.length; i++) {
                float[][] scores = (float[][]) result.get(SCORES[i]).orElseThrow().getValue();
                float[][] distances = (float[][]) result.get(BOXES[i]).orElseThrow().getValue();
                int stride = STRIDES[i];
                int cells = SIDE / stride;
                if (scores.length != 2 * cells * cells || distances.length != scores.length) {
                    throw new IllegalStateException("Unexpected SCRFD head dimensions.");
                }
                for (int j = 0; j < scores.length; j++) {
                    float confidence = scores[j][0];
                    if (confidence >= threshold) {
                        int x = (j / 2 % cells) * stride;
                        int y = (j / 2 / cells) * stride;
                        float[] offset = distances[j];
                        Box box = new Box(x - offset[0] * stride, y - offset[1] * stride,
                                          x + offset[2] * stride, y + offset[3] * stride, confidence);
                        if (box.right > box.left && box.bottom > box.top && box.right > 0
                                && box.bottom > 0 && box.left < image.cols() && box.top < image.rows()) {
                            boxes.add(box);
                        }
                    }
                }
            }
        }
        boxes.sort(Comparator.comparingDouble(Box::score).reversed());
        List<Box> accepted = new ArrayList<>();
        for (Box box : boxes) {
            if (accepted.stream().noneMatch(previous -> box.iou(previous) > 0.40)) {
                accepted.add(box);
            }
        }
        faces.create(accepted.size(), 15, CvType.CV_32FC1);
        float[] row = new float[15];
        for (int i = 0; i < accepted.size(); i++) {
            Box b = accepted.get(i);
            row[0] = b.left;
            row[1] = b.top;
            row[2] = b.right - b.left;
            row[3] = b.bottom - b.top;
            row[14] = b.score;
            faces.put(i, 0, row);
        }
        return 1;
    }

    @Override
    public void close() throws OrtException {
        try {
            session.close();
        } finally {
            padded.release();
        }
    }

    private record Box(float left, float top, float right, float bottom, float score) {
        double area() { return (right - left) * (bottom - top); }

        double iou(Box b) {
            double width = Math.max(0, Math.min(right, b.right) - Math.max(left, b.left));
            double height = Math.max(0, Math.min(bottom, b.bottom) - Math.max(top, b.top));
            double overlap = width * height;
            return overlap / (area() + b.area() - overlap);
        }
    }
}
