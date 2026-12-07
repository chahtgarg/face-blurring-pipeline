package org.faceblur.day11;

import android.app.Activity;
import android.app.Instrumentation;
import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.os.Build;
import android.os.Bundle;
import android.os.Debug;
import android.os.SystemClock;
import java.io.File;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.util.Arrays;
import org.json.JSONObject;
import org.opencv.android.OpenCVLoader;
import org.opencv.android.Utils;
import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.Size;
import org.opencv.dnn.Dnn;
import org.opencv.imgproc.Imgproc;
import org.opencv.objdetect.FaceDetectorYN;

/** An ADB-driven smoke test with one resident image and no storage or network permissions. */
public final class YuNetProbe extends Instrumentation {
    private static final String MODEL = "face_detection_yunet_2023mar.onnx";
    private static final int WARMUPS = 10;
    private static final int ITERATIONS = 120;

    @Override
    public void onCreate(Bundle arguments) {
        super.onCreate(arguments);
        start();
    }

    @Override
    public void onStart() {
        Bundle output = new Bundle();
        try {
            output.putString("day11_result", runProbe().toString());
            finish(Activity.RESULT_OK, output);
        } catch (Exception | LinkageError failure) {
            output.putString("day11_error", android.util.Log.getStackTraceString(failure));
            finish(Activity.RESULT_CANCELED, output);
        }
    }

    private JSONObject runProbe() throws Exception {
        Context context = getTargetContext();
        int initialPss = pssKiB();
        require(OpenCVLoader.initLocal(), "OpenCV native library failed to initialize.");
        Core.setNumThreads(1);

        File model = new File(context.getCacheDir(), MODEL);
        try (InputStream asset = context.getAssets().open(MODEL)) {
            Files.copy(asset, model.toPath(), StandardCopyOption.REPLACE_EXISTING);
        }
        Bitmap image;
        try (InputStream asset = context.getAssets().open("astronaut.png")) {
            image = BitmapFactory.decodeStream(asset);
        }
        require(image != null && image.getWidth() == 512 && image.getHeight() == 512,
                "Expected the 512 x 512 smoke-test fixture.");

        Mat rgba = new Mat();
        Mat bgr = new Mat();
        Mat blank = Mat.zeros(360, 640, CvType.CV_8UC3);
        Mat faces = new Mat();
        try {
            Utils.bitmapToMat(image, rgba);
            Imgproc.cvtColor(rgba, bgr, Imgproc.COLOR_RGBA2BGR);
            FaceDetectorYN detector = FaceDetectorYN.create(model.getAbsolutePath(), "",
                    bgr.size(), 0.80f, 0.30f, 5000, Dnn.DNN_BACKEND_OPENCV, Dnn.DNN_TARGET_CPU);
            for (int i = 0; i < WARMUPS; i++) {
                detect(detector, bgr, faces);
            }
            int warmPss = pssKiB();
            long[] durations = new long[ITERATIONS];
            for (int i = 0; i < durations.length; i++) {
                long start = SystemClock.elapsedRealtimeNanos();
                detect(detector, bgr, faces);
                durations[i] = SystemClock.elapsedRealtimeNanos() - start;
            }
            int measuredPss = pssKiB();
            require(faces.rows() == 1 && faces.cols() == 15, "Expected one astronaut face.");
            float[] face = new float[15];
            faces.get(0, 0, face);
            float centerX = face[0] + face[2] / 2;
            float centerY = face[1] + face[3] / 2;
            require(centerX >= 170 && centerX <= 280 && centerY >= 55 && centerY <= 190
                            && face[2] > 0 && face[3] > 0 && face[14] >= 0.80f && face[14] <= 1,
                    "Astronaut box or score outside smoke-test bounds.");

            detector.setInputSize(blank.size());
            detect(detector, blank, faces);
            require(faces.empty(), "A 640 x 360 blank frame produced a detection.");
            detector.setInputSize(new Size(512, 512));
            detect(detector, bgr, faces);
            require(faces.rows() == 1, "Detector failed to return to the original image size.");

            long total = Arrays.stream(durations).sum();
            Arrays.sort(durations);
            double meanMs = total / (durations.length * 1_000_000.0);
            return new JSONObject()
                    .put("model", Build.MODEL)
                    .put("android", Build.VERSION.RELEASE)
                    .put("sdk", Build.VERSION.SDK_INT)
                    .put("abi", Build.SUPPORTED_ABIS[0])
                    .put("opencv", Core.VERSION)
                    .put("backend", "OpenCV DNN CPU")
                    .put("opencv_threads", Core.getNumThreads())
                    .put("warmups", WARMUPS)
                    .put("iterations", ITERATIONS)
                    .put("face_box_xywh", new org.json.JSONArray(Arrays.copyOf(face, 4)))
                    .put("face_score", face[14])
                    .put("blank_detections", 0)
                    .put("dynamic_size_round_trip", true)
                    .put("detect_mean_ms", meanMs)
                    .put("detect_p95_ms", durations[(int) Math.ceil(0.95 * ITERATIONS) - 1] / 1_000_000.0)
                    .put("detect_only_fps", 1000 / meanMs)
                    .put("pss_before_opencv_kib", initialPss)
                    .put("pss_after_warmup_kib", warmPss)
                    .put("pss_after_timing_kib", measuredPss);
        } finally {
            faces.release();
            blank.release();
            bgr.release();
            rgba.release();
            image.recycle();
        }
    }

    private static void detect(FaceDetectorYN detector, Mat image, Mat faces) {
        require(detector.detect(image, faces) == 1, "YuNet returned an unsuccessful status.");
    }

    private static int pssKiB() {
        Debug.MemoryInfo info = new Debug.MemoryInfo();
        Debug.getMemoryInfo(info);
        return info.getTotalPss();
    }

    private static void require(boolean condition, String message) {
        if (!condition) {
            throw new IllegalStateException(message);
        }
    }
}
