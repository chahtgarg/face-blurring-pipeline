package org.faceblur.day11;

import android.app.Activity;
import android.app.Instrumentation;
import android.media.MediaCodec;
import android.media.MediaExtractor;
import android.media.MediaFormat;
import android.media.MediaMuxer;
import android.os.Bundle;
import java.io.File;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import org.json.JSONObject;

/** Separate post-process test of compressed AAC passthrough alongside verified silent AVC. */
public final class AacMuxProbe extends Instrumentation {
    private String videoName;
    private String run;

    @Override
    public void onCreate(Bundle arguments) {
        super.onCreate(arguments);
        videoName = arguments.getString("video", "");
        run = arguments.getString("run", "");
        start();
    }

    @Override
    public void onStart() {
        Bundle reply = new Bundle();
        try {
            reply.putString("day13_audio", remux().toString());
            finish(Activity.RESULT_OK, reply);
        } catch (Exception failure) {
            reply.putString("day13_error", android.util.Log.getStackTraceString(failure));
            finish(Activity.RESULT_CANCELED, reply);
        }
    }

    private JSONObject remux() throws Exception {
        require(videoName.matches("day12-[a-zA-Z0-9_-]{1,40}\\.mp4"), "Expected a video probe export.");
        require(run.matches("[a-zA-Z0-9_-]{1,40}"), "Invalid run name.");
        File dir = getTargetContext().getFilesDir();
        File output = new File(dir, "day13-audio-" + run + ".mp4");
        require(!output.exists(), "Choose an unused run name.");
        File staging = File.createTempFile("day13-aac-stage-", ".mp4", dir);
        try (Track video = new Track(new File(dir, videoName), MediaFormat.MIMETYPE_VIDEO_AVC);
             Track audio = new Track(new File(dir, "day13-source.m4a"), MediaFormat.MIMETYPE_AUDIO_AAC)) {
            MediaMuxer mux = new MediaMuxer(staging.getAbsolutePath(), MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4);
            try {
                int v = mux.addTrack(video.format);
                int a = mux.addTrack(audio.format);
                mux.start();
                MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();
                ByteBuffer data = ByteBuffer.allocateDirect(1_048_576);
                while (video.pts() >= 0 || audio.pts() >= 0) {
                    if (audio.pts() < 0 || (video.pts() >= 0 && video.pts() <= audio.pts())) {
                        video.copySample(mux, v, data, info);
                    } else {
                        audio.copySample(mux, a, data, info);
                    }
                }
                require(video.count > 0 && audio.count > 0 && video.first == 0, "Missing samples or nonzero video start.");
                long videoEnd = video.format.getLong(MediaFormat.KEY_DURATION);
                require(video.last < videoEnd && audio.last < videoEnd, "Sample starts beyond the video end.");
                info.set(0, 0, videoEnd, MediaCodec.BUFFER_FLAG_END_OF_STREAM);
                mux.writeSampleData(v, ByteBuffer.allocate(0), info);
                mux.stop();
            } finally {
                mux.release();
            }
            Files.move(staging.toPath(), output.toPath(), StandardCopyOption.ATOMIC_MOVE);
            return new JSONObject().put("output", output.getName())
                    .put("video_samples", video.count).put("audio_samples", audio.count)
                    .put("first_audio_us", audio.first).put("last_audio_us", audio.last);
        } finally {
            Files.deleteIfExists(staging.toPath());
        }
    }

    private static final class Track implements AutoCloseable {
        final MediaExtractor source = new MediaExtractor();
        final MediaFormat format;
        int count;
        long first = -1;
        long last = -1;

        Track(File input, String mime) throws Exception {
            try {
                source.setDataSource(input.getAbsolutePath());
                require(source.getTrackCount() == 1, "Expected one source track.");
                format = source.getTrackFormat(0);
                require(mime.equals(format.getString(MediaFormat.KEY_MIME)), "Unexpected track format.");
                source.selectTrack(0);
            } catch (Exception failure) {
                source.release();
                throw failure;
            }
        }

        long pts() { return source.getSampleTime(); }

        void copySample(MediaMuxer mux, int track, ByteBuffer data, MediaCodec.BufferInfo info) {
            long time = pts();
            int flags = source.getSampleFlags();
            require(time > last && source.getSampleSize() > 0 && source.getSampleSize() <= data.capacity()
                    && (flags & ~MediaExtractor.SAMPLE_FLAG_SYNC) == 0, "Unsupported or unordered packet.");
            data.clear();
            int size = source.readSampleData(data, 0);
            require(size == source.getSampleSize(), "Truncated packet.");
            info.set(0, size, time, (flags & MediaExtractor.SAMPLE_FLAG_SYNC) != 0
                    ? MediaCodec.BUFFER_FLAG_KEY_FRAME : 0);
            mux.writeSampleData(track, data, info);
            if (count++ == 0) first = time;
            last = time;
            source.advance();
        }

        @Override
        public void close() { source.release(); }
    }

    private static void require(boolean condition, String message) {
        if (!condition) throw new IllegalStateException(message);
    }
}
