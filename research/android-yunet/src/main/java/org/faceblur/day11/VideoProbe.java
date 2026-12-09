package org.faceblur.day11;

import android.app.Activity;
import android.app.Instrumentation;
import android.content.Context;
import android.graphics.ImageFormat;
import android.graphics.Rect;
import android.media.Image;
import android.media.MediaCodec;
import android.media.MediaCodecInfo;
import android.media.MediaExtractor;
import android.media.MediaFormat;
import android.media.MediaMuxer;
import android.os.Bundle;
import android.os.Debug;
import android.os.SystemClock;
import java.io.File;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.security.MessageDigest;
import java.util.Arrays;
import java.util.HashSet;
import java.util.Set;
import org.json.JSONArray;
import org.json.JSONObject;
import org.opencv.android.OpenCVLoader;
import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.dnn.Dnn;
import org.opencv.imgproc.Imgproc;
import org.opencv.objdetect.FaceDetectorYN;

/** Offline, video-only Android benchmark. Publishes to app-private storage after validation. */
public final class VideoProbe extends Instrumentation {
    private static final String AVC = MediaFormat.MIMETYPE_VIDEO_AVC;
    private static final int FLEXIBLE = MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible;
    private static final int EOS = MediaCodec.BUFFER_FLAG_END_OF_STREAM;
    private static final long WAIT_US = 2_000;
    private static final long STALL_NS = 10_000_000_000L;
    private String runId;
    private String requestedAuditFrames;
    private String requestedConfidence;
    private String requestedPadding;
    private String requestedWidth;
    private String requestedDetector;

    @Override
    public void onCreate(Bundle args) {
        super.onCreate(args);
        runId = args.getString("run", "video");
        requestedAuditFrames = args.getString("audit", "");
        requestedConfidence = args.getString("confidence", "0.80");
        requestedPadding = args.getString("padding", "0.25");
        requestedWidth = args.getString("inference_width", "0");
        requestedDetector = args.getString("detector", "yunet");
        start();
    }

    @Override
    public void onStart() {
        Bundle result = new Bundle();
        try {
            require(runId.matches("[a-zA-Z0-9_-]{1,40}"), "Invalid run name.");
            result.putString("day12_result", runBenchmark().toString());
            finish(Activity.RESULT_OK, result);
        } catch (Exception | LinkageError failure) {
            result.putString("day12_error", android.util.Log.getStackTraceString(failure));
            finish(Activity.RESULT_CANCELED, result);
        }
    }

    private JSONObject runBenchmark() throws Exception {
        require("yunet".equals(requestedDetector) || "scrfd".equals(requestedDetector),
                "Unknown experimental detector.");
        DetectorOptions options = new DetectorOptions(requestedDetector, Float.parseFloat(requestedConfidence),
                Double.parseDouble(requestedPadding), Integer.parseInt(requestedWidth));
        require(options.confidence >= 0 && options.confidence <= 1 && options.padding >= 0
                && options.padding <= 1 && (options.width == 0 || options.width >= 32),
                "Invalid experimental detector settings.");
        Context context = getTargetContext();
        File input = new File(context.getFilesDir(), "day12-input.mp4");
        File output = new File(context.getFilesDir(), "day12-" + runId + ".mp4");
        require(input.isFile(), "Import day12-input.mp4 into the app files directory.");
        require(!output.exists(), "Choose an unused run name.");
        int initialPss = pss();
        long start = now();
        long cpuStart = android.os.Process.getElapsedCpuTime();
        require(OpenCVLoader.initLocal(), "Cannot initialize OpenCV.");
        Core.setNumThreads(1);
        File model;
        if ("scrfd".equals(options.name)) {
            model = new File(context.getFilesDir(), "det_500m.onnx");
            byte[] digest = MessageDigest.getInstance("SHA-256").digest(Files.readAllBytes(model.toPath()));
            require(Arrays.equals(digest, SCRFD_SHA256), "Unexpected SCRFD checkpoint.");
        } else {
            model = new File(context.getCacheDir(), "face_detection_yunet_2023mar.onnx");
            try (InputStream asset = context.getAssets().open(model.getName())) {
                Files.copy(asset, model.toPath(), StandardCopyOption.REPLACE_EXISTING);
            }
        }

        File staging = File.createTempFile("day12-staging-", ".mp4", context.getFilesDir());
        try {
            Set<Integer> auditFrames = new HashSet<>();
            if (!requestedAuditFrames.isEmpty()) {
                for (String index : requestedAuditFrames.split(",", -1)) {
                    int value = Integer.parseInt(index);
                    require(value >= 0 && auditFrames.size() < 50 && auditFrames.add(value),
                            "Audit expects up to 50 unique nonnegative frame indices.");
                }
            }
            Result result = transcode(input, staging, model, auditFrames, options);
            require(result.input.matches(result.decoded) && result.input.matches(result.encoded),
                    "Input, decoder and encoder disagree on frame count, order or PTS.");
            long verificationStart = now();
            verifyOutput(staging, result);
            double verificationMs = ms(now() - verificationStart);
            Files.move(staging.toPath(), output.toPath(), StandardCopyOption.ATOMIC_MOVE);
            double wallMs = ms(now() - start);
            long cpuMs = android.os.Process.getElapsedCpuTime() - cpuStart;
            JSONObject report = new JSONObject()
                    .put("output", output.getName())
                    .put("width", result.width).put("height", result.height)
                    .put("duration_us", result.duration)
                    .put("frames", result.decoded.count)
                    .put("source_frames_per_second", result.decoded.count * 1e6 / result.duration)
                    .put("decoder", result.decoderName).put("encoder", result.encoderName)
                    .put("opencv_threads", Core.getNumThreads())
                    .put("detector", options.name)
                    .put("confidence", options.confidence).put("padding", options.padding)
                    .put("inference_width", result.inferWidth).put("inference_height", result.inferHeight)
                    .put("faces", result.faces).put("frames_with_faces", result.framesWithFaces)
                    .put("wall_ms", wallMs).put("processing_fps", 1000 * result.decoded.count / wallMs)
                    .put("decode_api_ms", ms(result.decodeNs)).put("encode_api_ms", ms(result.encodeNs))
                    .put("conversion_ms", ms(result.conversionNs)).put("mux_ms", ms(result.muxNs))
                    .put("detection_ms", ms(result.detectNs))
                    .put("detection_mean_ms", ms(result.detectNs) / result.decoded.count)
                    .put("blur_ms", ms(result.blurNs)).put("verification_ms", verificationMs)
                    .put("app_cpu_ms", cpuMs).put("app_cpu_one_core_percent", 100 * cpuMs / wallMs)
                    .put("pss_before_opencv_kib", initialPss)
                    .put("pss_max_sample_kib", Math.max(result.maxPss, pss()))
                    .put("timeline_verified", true);
            if (!auditFrames.isEmpty()) {
                report.put("mask_audit", result.maskAudit);
            }
            return report;
        } finally {
            Files.deleteIfExists(staging.toPath());
        }
    }

    private Result transcode(File input, File output, File model, Set<Integer> auditFrames,
                             DetectorOptions options) throws Exception {
        MediaExtractor source = new MediaExtractor();
        try {
            source.setDataSource(input.getAbsolutePath());
            MediaFormat format = videoFormat(source);
            Result r = new Result(format, auditFrames, options);
            source.selectTrack(0);
            format.setInteger(MediaFormat.KEY_COLOR_FORMAT, FLEXIBLE);
            MediaFormat target = MediaFormat.createVideoFormat(AVC, r.width, r.height);
            target.setInteger(MediaFormat.KEY_COLOR_FORMAT, FLEXIBLE);
            target.setInteger(MediaFormat.KEY_BIT_RATE, 3_000_000);
            target.setInteger(MediaFormat.KEY_FRAME_RATE, r.nominalFps);
            target.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1);
            target.setInteger(MediaFormat.KEY_MAX_B_FRAMES, 0);
            target.setInteger(MediaFormat.KEY_COLOR_RANGE, MediaFormat.COLOR_RANGE_LIMITED);
            target.setInteger(MediaFormat.KEY_COLOR_STANDARD, MediaFormat.COLOR_STANDARD_BT601_NTSC);
            target.setInteger(MediaFormat.KEY_COLOR_TRANSFER, MediaFormat.COLOR_TRANSFER_SDR_VIDEO);

            try (Codec decoder = new Codec(false, format);
                 Codec encoder = new Codec(true, target);
                 EncodedOutput sink = new EncodedOutput(output, encoder.codec, r)) {
                r.decoderName = decoder.codec.getName();
                r.encoderName = encoder.codec.getName();
                processFrames(source, decoder.codec, sink, model, r);
            }
            return r;
        } finally {
            source.release();
        }
    }

    private void processFrames(MediaExtractor source, MediaCodec decoder, EncodedOutput sink,
                               File model, Result r) throws Exception {
        Mat packed = new Mat(r.height * 3 / 2, r.width, CvType.CV_8UC1);
        Mat bgr = new Mat();
        Mat faces = new Mat();
        Mat resized = new Mat();
        byte[] pixels = new byte[r.width * r.height * 3 / 2];
        MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();
        boolean fedAll = false;
        boolean decodedAll = false;
        long lastProgress = now();
        r.sampleMemory();
        try (FrameDetector detector = openDetector(model, r)) {
            while (!decodedAll) {
                long start = now();
                if (!fedAll) {
                    int slot = decoder.dequeueInputBuffer(0);
                    if (slot >= 0) {
                        ByteBuffer payload = decoder.getInputBuffer(slot);
                        require(payload != null, "Missing decoder input buffer.");
                        payload.clear();
                        int size = source.readSampleData(payload, 0);
                        fedAll = size < 0;
                        long pts = fedAll ? r.duration : source.getSampleTime();
                        if (!fedAll) {
                            r.input.append(pts);
                            source.advance();
                        }
                        decoder.queueInputBuffer(slot, 0, Math.max(size, 0), pts, fedAll ? EOS : 0);
                        lastProgress = now();
                    }
                }
                int slot = decoder.dequeueOutputBuffer(info, WAIT_US);
                r.decodeNs += now() - start;
                if (slot >= 0) {
                    decodedAll = (info.flags & EOS) != 0;
                    try {
                        if (info.size > 0 && (info.flags & MediaCodec.BUFFER_FLAG_CODEC_CONFIG) == 0) {
                            r.decoded.append(info.presentationTimeUs);
                            processFrame(decoder.getOutputImage(slot), info.presentationTimeUs,
                                    detector, packed, bgr, faces, resized, pixels, sink, r);
                        }
                    } finally {
                        decoder.releaseOutputBuffer(slot, false);
                    }
                    lastProgress = now();
                }
                sink.drain(0);
                require(now() - lastProgress < STALL_NS, "Decoder stalled.");
            }
            require(r.decoded.count > 0 && r.duration > r.decoded.last, "Invalid source timeline.");
            sink.finish();
            r.sampleMemory();
        } finally {
            faces.release();
            resized.release();
            bgr.release();
            packed.release();
        }
    }

    private static FrameDetector openDetector(File model, Result r) throws Exception {
        if ("scrfd".equals(r.options.name)) {
            return new ScrfdProbeDetector(model.getAbsolutePath(), r.options.confidence);
        }
        FaceDetectorYN yunet = FaceDetectorYN.create(model.getAbsolutePath(), "",
                new Size(r.inferWidth, r.inferHeight), r.options.confidence, 0.30f, 5000,
                Dnn.DNN_BACKEND_OPENCV, Dnn.DNN_TARGET_CPU);
        return yunet::detect;
    }

    private static void processFrame(Image image, long pts, FrameDetector detector, Mat packed,
                                     Mat bgr, Mat faces, Mat resized, byte[] pixels,
                                     EncodedOutput sink, Result r)
            throws Exception {
        long start = now();
        transfer420(image, pixels, r.width, r.height, false);
        packed.put(0, 0, pixels);
        Imgproc.cvtColor(packed, bgr, Imgproc.COLOR_YUV2BGR_I420);
        r.conversionNs += now() - start;
        start = now();
        Mat detectionInput = bgr;
        if (r.inferWidth != r.width) {
            Imgproc.resize(bgr, resized, new Size(r.inferWidth, r.inferHeight), 0, 0, Imgproc.INTER_AREA);
            detectionInput = resized;
        }
        require(detector.detect(detectionInput, faces) == 1, "Detection failed at PTS " + pts);
        r.detectNs += now() - start;
        start = now();
        int index = r.decoded.count - 1;
        JSONArray rectangles = r.auditFrames.contains(index) ? new JSONArray() : null;
        blurFaces(bgr, faces, rectangles, r);
        r.blurNs += now() - start;
        if (rectangles != null) {
            r.maskAudit.put(new JSONObject().put("frame", index).put("pts_us", pts)
                    .put("rectangles", rectangles));
        }
        if (!faces.empty()) {
            r.framesWithFaces++;
            r.faces += faces.rows();
        }
        start = now();
        Imgproc.cvtColor(bgr, packed, Imgproc.COLOR_BGR2YUV_I420);
        packed.get(0, 0, pixels);
        r.conversionNs += now() - start;
        sink.submit(pixels, pts);
        if (r.decoded.count % 25 == 0) {
            r.sampleMemory();
        }
    }

    private static void blurFaces(Mat bgr, Mat faces, JSONArray rectangles, Result r) {
        require(faces.empty() || faces.cols() == 15, "Malformed YuNet result.");
        float[] box = new float[15];
        for (int i = 0; i < faces.rows(); i++) {
            faces.get(i, 0, box);
            if (r.inferWidth != r.width) {
                float scaleX = (float) r.width / r.inferWidth;
                float scaleY = (float) r.height / r.inferHeight;
                box[0] *= scaleX;
                box[1] *= scaleY;
                box[2] *= scaleX;
                box[3] *= scaleY;
            }
            require(Float.isFinite(box[0]) && Float.isFinite(box[1]) && Float.isFinite(box[2])
                    && Float.isFinite(box[3]) && box[2] > 0 && box[3] > 0
                    && box[0] < bgr.cols() && box[1] < bgr.rows()
                    && box[0] + box[2] > 0 && box[1] + box[3] > 0, "Invalid face region.");
            double px = box[2] * r.options.padding;
            double py = box[3] * r.options.padding;
            int left = (int) Math.floor(Math.max(0, box[0] - px));
            int top = (int) Math.floor(Math.max(0, box[1] - py));
            int right = (int) Math.ceil(Math.min(bgr.cols(), (double) box[0] + box[2] + px));
            int bottom = (int) Math.ceil(Math.min(bgr.rows(), (double) box[1] + box[3] + py));
            Mat roi = bgr.submat(top, bottom, left, right);
            try {
                if (Math.min(roi.rows(), roi.cols()) < 8) {
                    roi.setTo(Scalar.all(0));
                } else {
                    double sigma = Math.max(3.0, Math.max(roi.rows(), roi.cols()) * 0.25);
                    Imgproc.GaussianBlur(roi, roi, new Size(0, 0), sigma, sigma, Core.BORDER_ISOLATED);
                }
                if (rectangles != null) {
                    rectangles.put(new JSONArray().put(left).put(top).put(right).put(bottom));
                }
            } finally {
                roi.release();
            }
        }
    }

    /** Copy the visible 4:2:0 planes with the layout actually supplied by each codec. */
    private static void transfer420(Image image, byte[] packed, int width, int height, boolean write) {
        require(image != null && image.getFormat() == ImageFormat.YUV_420_888, "Codec did not supply flexible YUV420.");
        Rect crop = image.getCropRect();
        require(crop.width() == width && crop.height() == height
                && (crop.left & 1) == 0 && (crop.top & 1) == 0, "Unsupported codec crop.");
        Image.Plane[] planes = image.getPlanes();
        require(planes.length == 3, "Expected three YUV420 planes.");
        int offset = 0;
        for (int i = 0; i < planes.length; i++) {
            Image.Plane plane = planes[i];
            int shift = i == 0 ? 0 : 1;
            int columns = width >> shift;
            int rows = height >> shift;
            int stride = plane.getRowStride();
            int step = plane.getPixelStride();
            ByteBuffer data = plane.getBuffer();
            int base = data.position() + (crop.top >> shift) * stride + (crop.left >> shift) * step;
            for (int y = 0; y < rows; y++) {
                int row = base + y * stride;
                if (step == 1) {
                    data.position(row);
                    if (write) data.put(packed, offset, columns);
                    else data.get(packed, offset, columns);
                    offset += columns;
                } else {
                    for (int x = 0; x < columns; x++) {
                        if (write) data.put(row + x * step, packed[offset++]);
                        else packed[offset++] = data.get(row + x * step);
                    }
                }
            }
        }
    }

    private static MediaFormat videoFormat(MediaExtractor source) {
        require(source.getTrackCount() == 1,
                "Expected one video track without audio, found " + source.getTrackCount());
        MediaFormat format = source.getTrackFormat(0);
        require(AVC.equals(format.getString(MediaFormat.KEY_MIME))
                && format.getInteger(MediaFormat.KEY_ROTATION, 0) == 0, "Expected unrotated AVC.");
        return format;
    }

    private static void verifyOutput(File path, Result expected) throws Exception {
        MediaExtractor check = new MediaExtractor();
        try {
            check.setDataSource(path.getAbsolutePath());
            MediaFormat format = videoFormat(check);
            require(format.getInteger(MediaFormat.KEY_WIDTH) == expected.width
                    && format.getInteger(MediaFormat.KEY_HEIGHT) == expected.height
                    && format.getLong(MediaFormat.KEY_DURATION) == expected.duration,
                    "Output geometry or duration changed: " + format);
            check.selectTrack(0);
            Timeline timeline = new Timeline();
            do {
                if (check.getSampleTime() < 0) break;
                timeline.append(check.getSampleTime());
            } while (check.advance());
            require(expected.input.matches(timeline), "Muxed frame count, order or PTS changed.");
        } finally {
            check.release();
        }
    }

    private static final class Codec implements AutoCloseable {
        final MediaCodec codec;

        Codec(boolean encoder, MediaFormat format) throws Exception {
            codec = encoder ? MediaCodec.createEncoderByType(AVC) : MediaCodec.createDecoderByType(AVC);
            try {
                codec.configure(format, null, null, encoder ? MediaCodec.CONFIGURE_FLAG_ENCODE : 0);
                codec.start();
            } catch (RuntimeException failure) {
                codec.release();
                throw failure;
            }
        }

        @Override
        public void close() {
            codec.release();
        }
    }

    private static final class EncodedOutput implements AutoCloseable {
        final MediaCodec encoder;
        final MediaMuxer mux;
        final Result result;
        final MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();
        int track = -1;
        boolean ended;

        EncodedOutput(File path, MediaCodec encoder, Result result) throws Exception {
            this.encoder = encoder;
            this.result = result;
            mux = new MediaMuxer(path.getAbsolutePath(), MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4);
        }

        int inputSlot() throws Exception {
            long start = now();
            while (now() - start < STALL_NS) {
                drain(0);
                long before = now();
                int index = encoder.dequeueInputBuffer(WAIT_US);
                result.encodeNs += now() - before;
                if (index >= 0) return index;
            }
            throw new IllegalStateException("Encoder input stalled.");
        }

        void submit(byte[] pixels, long pts) throws Exception {
            int index = inputSlot();
            long start = now();
            transfer420(encoder.getInputImage(index), pixels, result.width, result.height, true);
            result.conversionNs += now() - start;
            start = now();
            encoder.queueInputBuffer(index, 0, pixels.length, pts, 0);
            result.encodeNs += now() - start;
        }

        void drain(long timeoutUs) throws Exception {
            while (!ended) {
                long start = now();
                int index = encoder.dequeueOutputBuffer(info, timeoutUs);
                result.encodeNs += now() - start;
                timeoutUs = 0;
                if (index == MediaCodec.INFO_TRY_AGAIN_LATER) return;
                if (index == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                    require(track < 0, "Encoder changed output format after mux start.");
                    start = now();
                    track = mux.addTrack(encoder.getOutputFormat());
                    mux.start();
                    result.muxNs += now() - start;
                } else if (index >= 0) {
                    try {
                        if (info.size > 0 && (info.flags & MediaCodec.BUFFER_FLAG_CODEC_CONFIG) == 0) {
                            result.encoded.append(info.presentationTimeUs);
                            ByteBuffer payload = encoder.getOutputBuffer(index);
                            require(track >= 0 && payload != null, "Missing encoder payload or mux track.");
                            start = now();
                            mux.writeSampleData(track, payload, info);
                            result.muxNs += now() - start;
                        }
                        ended = (info.flags & EOS) != 0;
                    } finally {
                        start = now();
                        encoder.releaseOutputBuffer(index, false);
                        result.encodeNs += now() - start;
                    }
                }
            }
        }

        void finish() throws Exception {
            int index = inputSlot();
            long start = now();
            encoder.queueInputBuffer(index, 0, 0, result.duration, EOS);
            result.encodeNs += now() - start;
            long deadline = now() + STALL_NS;
            while (!ended && now() < deadline) drain(WAIT_US);
            require(ended && track >= 0 && result.encoded.count > 0, "Encoder did not complete.");
            start = now();
            info.set(0, 0, result.duration, EOS);
            mux.writeSampleData(track, ByteBuffer.allocate(0), info);
            mux.stop();
            result.muxNs += now() - start;
        }

        @Override
        public void close() {
            mux.release();
        }
    }

    private static final class Timeline {
        final MessageDigest digest = MessageDigest.getInstance("SHA-256");
        final ByteBuffer timestamp = ByteBuffer.allocate(Long.BYTES);
        int count;
        long last = -1;
        byte[] signature;

        Timeline() throws Exception {}

        void append(long pts) {
            require(count == 0 ? pts == 0 : pts > last, "Expected zero-start, increasing PTS. Got " + pts);
            digest.update(timestamp.putLong(0, pts).array());
            last = pts;
            count++;
        }

        byte[] hash() {
            if (signature == null) signature = digest.digest();
            return signature;
        }

        boolean matches(Timeline other) {
            return count == other.count && Arrays.equals(hash(), other.hash());
        }
    }

    private record DetectorOptions(String name, float confidence, double padding, int width) {}

    interface FrameDetector extends AutoCloseable {
        int detect(Mat image, Mat faces) throws Exception;

        @Override
        default void close() throws Exception {}
    }

    private static final byte[] SCRFD_SHA256 = {
        0x5e, 0x44, 0x47, (byte) 0xf5, 0x02, 0x45, (byte) 0xbb, (byte) 0xd7,
        (byte) 0x96, 0x6b, (byte) 0xd6, (byte) 0xc0, (byte) 0xfa, 0x52, (byte) 0x93, (byte) 0x8c,
        0x61, 0x47, 0x4a, 0x04, (byte) 0xec, 0x7d, (byte) 0xef, 0x48,
        0x75, 0x36, 0x68, (byte) 0xa9, (byte) 0xd8, (byte) 0xb4, (byte) 0xea, 0x3a
    };

    private static final class Result {
        final Timeline input = new Timeline();
        final Timeline decoded = new Timeline();
        final Timeline encoded = new Timeline();
        final int width, height, nominalFps;
        final int inferWidth, inferHeight;
        final long duration;
        final DetectorOptions options;
        final Set<Integer> auditFrames;
        final JSONArray maskAudit = new JSONArray();
        int faces, framesWithFaces, maxPss;
        long decodeNs, encodeNs, conversionNs, muxNs, detectNs, blurNs;
        String decoderName, encoderName;

        Result(MediaFormat format, Set<Integer> auditFrames, DetectorOptions options) throws Exception {
            this.auditFrames = auditFrames;
            this.options = options;
            width = format.getInteger(MediaFormat.KEY_WIDTH);
            height = format.getInteger(MediaFormat.KEY_HEIGHT);
            require(width > 0 && height > 0 && width % 2 == 0 && height % 2 == 0, "Expected even video dimensions.");
            inferWidth = options.width == 0 ? width : options.width;
            inferHeight = (int) Math.round((double) inferWidth * height / width);
            require(inferWidth <= width && inferHeight >= 32, "Expected inference downscaling, with both dimensions at least 32.");
            require(format.getInteger(MediaFormat.KEY_COLOR_STANDARD, 0) == MediaFormat.COLOR_STANDARD_BT601_NTSC
                    && format.getInteger(MediaFormat.KEY_COLOR_RANGE, 0) == MediaFormat.COLOR_RANGE_LIMITED
                    && format.getInteger(MediaFormat.KEY_COLOR_TRANSFER, 0) == MediaFormat.COLOR_TRANSFER_SDR_VIDEO,
                    "Expected explicitly tagged limited-range BT.601 SDR: " + format);
            duration = format.getLong(MediaFormat.KEY_DURATION);
            nominalFps = format.getInteger(MediaFormat.KEY_FRAME_RATE);
            require(duration > 0 && nominalFps > 0, "Missing positive source duration or frame rate.");
        }

        void sampleMemory() {
            maxPss = Math.max(maxPss, pss());
        }
    }

    private static int pss() {
        Debug.MemoryInfo info = new Debug.MemoryInfo();
        Debug.getMemoryInfo(info);
        return info.getTotalPss();
    }

    private static long now() { return SystemClock.elapsedRealtimeNanos(); }
    private static double ms(long nanos) { return nanos / 1_000_000.0; }

    private static void require(boolean ok, String message) {
        if (!ok) throw new IllegalStateException(message);
    }
}
