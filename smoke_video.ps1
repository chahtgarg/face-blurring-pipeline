$ErrorActionPreference = 'Stop'

function Invoke-Checked {
    param([string] $Tool, [string[]] $Arguments)

    & $Tool @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Tool exited with code $LASTEXITCODE."
    }
}

$null = Get-Command ffmpeg, ffprobe -CommandType Application
$runName = 'run-' + [Guid]::NewGuid().ToString('N')
$runDir = Join-Path (Join-Path $PSScriptRoot '.video-smoke') $runName
$null = New-Item -ItemType Directory -Path $runDir
$source = Join-Path $runDir 'source.mp4'
$converted = Join-Path $runDir 'converted.mp4'
$framePattern = Join-Path $runDir 'frame-%02d.png'

# Omit one out of every four frames while keeping the surviving timestamps.
Invoke-Checked ffmpeg @(
    '-hide_banner', '-loglevel', 'error', '-n',
    '-f', 'lavfi', '-i', 'testsrc2=size=320x240:rate=12:duration=2',
    '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=48000:duration=2',
    '-map', '0:v:0', '-map', '1:a:0',
    '-vf', "select='not(eq(mod(n,4),1))'",
    '-fps_mode', 'vfr', '-video_track_timescale', '12000',
    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac', $source
)

$probe = Invoke-Checked ffprobe @(
    '-v', 'error', '-show_streams', '-show_format', '-of', 'json', $source
) | ConvertFrom-Json
$video = $probe.streams | Where-Object codec_type -eq 'video'
$audio = $probe.streams | Where-Object codec_type -eq 'audio'
if ($video.width -ne 320 -or $video.height -ne 240 -or $video.time_base -ne '1/12000') {
    throw 'Unexpected fixture video metadata.'
}
if ($audio.codec_name -ne 'aac' -or $audio.sample_rate -ne '48000' -or $audio.channels -ne 1) {
    throw 'Unexpected fixture audio metadata.'
}

$frameOptions = @(
    '-v', 'error', '-select_streams', 'v:0', '-show_frames',
    '-show_entries', 'frame=pts,pts_time,width,height', '-of', 'json'
)
$frames = (Invoke-Checked ffprobe ($frameOptions + $source) | ConvertFrom-Json).frames
$expectedPts = @(0..23 | Where-Object { $_ % 4 -ne 1 } | ForEach-Object { $_ * 1000 })
if (($frames.pts -join ',') -ne ($expectedPts -join ',') -or
    @($frames | Where-Object { $_.width -ne 320 -or $_.height -ne 240 }).Count -ne 0) {
    throw 'Source frame dimensions or variable frame timestamps differ from the fixture design.'
}

Invoke-Checked ffmpeg @(
    '-hide_banner', '-loglevel', 'error', '-n', '-i', $source,
    '-map', '0:v:0', '-frames:v', '3', '-fps_mode', 'passthrough', $framePattern
)
$images = @(Get-ChildItem -LiteralPath $runDir -Filter 'frame-*.png')
if ($images.Count -ne 3) {
    throw 'Expected three extracted PNGs.'
}
foreach ($image in $images) {
    $png = (Invoke-Checked ffprobe @(
        '-v', 'error', '-show_entries', 'stream=width,height', '-of', 'json', $image.FullName
    ) | ConvertFrom-Json).streams
    if ($png.width -ne 320 -or $png.height -ne 240) {
        throw "Unexpected dimensions in $($image.Name)."
    }
}

Invoke-Checked ffmpeg @(
    '-hide_banner', '-loglevel', 'error', '-n', '-i', $source,
    '-map', '0:v:0', '-map', '0:a:0', '-c:v', 'libx264', '-crf', '28',
    '-enc_time_base:v', 'demux', '-fps_mode', 'passthrough', '-video_track_timescale', '12000',
    '-c:a', 'copy', $converted
)
$convertedTimeBase = Invoke-Checked ffprobe @(
    '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=time_base',
    '-of', 'default=noprint_wrappers=1:nokey=1', $converted
)
$convertedFrames = (Invoke-Checked ffprobe ($frameOptions + $converted) | ConvertFrom-Json).frames
if ($convertedTimeBase -ne $video.time_base -or
    ($convertedFrames.pts -join ',') -ne ($frames.pts -join ',')) {
    throw 'Video timestamps changed during conversion.'
}

$packetOptions = @(
    '-v', 'error', '-select_streams', 'a:0', '-show_packets', '-show_data_hash', 'SHA256',
    '-show_entries', 'packet=pts,duration,data_hash', '-of', 'compact=p=0'
)
$sourcePackets = @(Invoke-Checked ffprobe ($packetOptions + $source))
$convertedPackets = @(Invoke-Checked ffprobe ($packetOptions + $converted))
if ($sourcePackets.Count -eq 0 -or
    @($sourcePackets | Where-Object { $_ -notmatch 'data_hash=SHA256:[0-9a-fA-F]{64}' }).Count -ne 0 -or
    ($sourcePackets -join "`n") -cne ($convertedPackets -join "`n")) {
    throw 'Audio packet timestamps, durations or payload hashes changed during conversion.'
}

[pscustomobject]@{
    Source = $source
    Converted = $converted
    ContainerDurationSeconds = $probe.format.duration
    VideoCodec = $video.codec_name
    Dimensions = "$($video.width) x $($video.height)"
    VideoTimeBase = $video.time_base
    DecodedFrames = $frames.Count
    FirstThreePtsSeconds = (($frames | Select-Object -First 3).pts_time -join ', ')
    ExtractedPngs = $images.Count
    ConversionVideoPts = 'all identical'
    Audio = "$($audio.codec_name), $($audio.sample_rate) Hz, $($audio.channels) channel"
    MatchingAudioPackets = $sourcePackets.Count
}
