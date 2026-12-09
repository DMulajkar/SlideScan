package app.slidescan

import android.content.Context
import android.hardware.camera2.CameraCharacteristics as C
import android.hardware.camera2.CameraManager
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel

/**
 * Native Camera2 side of lib/capture.dart. Written 2026-12-09, NOT yet compiled or run on a phone.
 *
 * probeCameras: dumps what each camera id allows (Phase F1; answers the wiki's open questions about lenses, hardware
 *   level, timestamp source, stabilisation, intrinsics). No camera is opened, so it needs no CAMERA permission.
 * start / stop: Phase F2. Plan: Camera2 session with a MediaRecorder surface (4K SDR, stabilisation off), a 960 px
 *   YUV ImageReader for the coach, a Flutter SurfaceProducer texture for the preview, AF/AE/AWB locked after a settle,
 *   and a per-frame CSV from the capture callback (timestamp, exposure, ISO, focus distance, intrinsics, active
 *   physical id). Needs the CAMERA runtime permission and the camera foreground-service type on Android 14+.
 */
class CapturePlugin(private val ctx: Context) : MethodChannel.MethodCallHandler {
    override fun onMethodCall(call: MethodCall, result: MethodChannel.Result) {
        when (call.method) {
            "probeCameras" -> try { result.success(probe()) } catch (e: Exception) { result.error("probe", e.message, null) }
            else -> result.notImplemented()
        }
    }

    private fun probe(): List<Map<String, Any?>> {
        val m = ctx.getSystemService(Context.CAMERA_SERVICE) as CameraManager
        return m.cameraIdList.map { id ->
            val c = m.getCameraCharacteristics(id)
            mapOf(
                "id" to id,
                "facing" to c.get(C.LENS_FACING),                       // 0 front, 1 back, 2 external
                "physicalIds" to c.physicalCameraIds.toList(),          // empty = not a logical multi-camera
                "focalLengthsMm" to c.get(C.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.toList(),
                "sensorSizeMm" to c.get(C.SENSOR_INFO_PHYSICAL_SIZE)?.let { listOf(it.width, it.height) },
                "pixelArray" to c.get(C.SENSOR_INFO_PIXEL_ARRAY_SIZE)?.let { listOf(it.width, it.height) },
                "zoomRatioRange" to c.get(C.CONTROL_ZOOM_RATIO_RANGE)?.let { listOf(it.lower, it.upper) },
                "minFocusDistanceDiopters" to c.get(C.LENS_INFO_MINIMUM_FOCUS_DISTANCE),
                "hardwareLevel" to c.get(C.INFO_SUPPORTED_HARDWARE_LEVEL), // 0 LIMITED, 1 FULL, 2 LEGACY, 3 LEVEL_3, 4 EXTERNAL
                "timestampSource" to c.get(C.SENSOR_INFO_TIMESTAMP_SOURCE), // 1 = REALTIME (needed to sync gyro with frames)
                "focusDistanceCalibration" to c.get(C.LENS_INFO_FOCUS_DISTANCE_CALIBRATION),
                "videoStabilizationModes" to c.get(C.CONTROL_AVAILABLE_VIDEO_STABILIZATION_MODES)?.toList(),
                "opticalStabilizationModes" to c.get(C.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION)?.toList(),
                "intrinsicCalibration" to c.get(C.LENS_INTRINSIC_CALIBRATION)?.toList(), // fx, fy, cx, cy, s in pixels
                "capabilities" to c.get(C.REQUEST_AVAILABLE_CAPABILITIES)?.toList(),
            )
        }
    }
}
