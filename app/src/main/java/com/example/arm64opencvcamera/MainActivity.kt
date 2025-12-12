package com.example.arm64opencvcamera

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.util.Log
import android.widget.Toast
import android.view.SurfaceView
import android.view.ViewGroup
import android.widget.Button
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import org.opencv.android.*
import org.opencv.calib3d.Calib3d
import org.opencv.core.*
import org.opencv.imgproc.Imgproc
import org.opencv.objdetect.FaceDetectorYN
import kotlin.math.*
import java.io.File
import android.os.SystemClock

class MainActivity : AppCompatActivity(), CameraBridgeViewBase.CvCameraViewListener2 {

    companion object {
        private const val TAG = "YuNetPose"
        private const val MODEL_NAME = "face_detection_yunet_2023mar.onnx"
        private const val INPUT_W = 320.0
        private const val INPUT_H = 320.0
        private const val DETECT_INTERVAL = 1
        private const val CALIB_FRAMES = 20  // ringan saja
        // FLOPs referensi YuNet_n input 320x320: 149 MFlops (sumber: libfacedetection.train README)
        private const val YUNET_FLOPS = 149_000_000.0
        private const val YUNET_GFLOPS = YUNET_FLOPS / 1_000_000_000.0
    }

    private var cameraView: CameraBridgeViewBase? = null
    private var usingCamera2 = true
    private var permissionGranted = false
    private var started = false
    private val handler = Handler(Looper.getMainLooper())

    private var faceDetector: FaceDetectorYN? = null
    private var modelPath: String = ""
    private var frameCount = 0L

    private var frameW = 0
    private var frameH = 0

    // Smoothing (exponential)
    private val alpha = 0.6
    private var smPitch = 0.0
    private var smYaw = 0.0
    private var smRoll = 0.0

    // Frame timing metrics (exponential smoothing)
    private val procAlpha = 0.2
    private var lastProcMs = 0.0
    private var avgProcMs = Double.NaN
    private var lastFps = 0.0
    private var avgFps = Double.NaN

    // Baseline offset (opsional)
    private var baselinePitch = 0.0
    private var baselineYaw = 0.0
    private var baselineRoll = 0.0
    private var sumPitch = 0.0
    private var sumYaw = 0.0
    private var sumRoll = 0.0
    private var calibCount = 0
    private var calibrated = false

    // Direction classification
    private var lastDir = "TENGAH"
    private val yawThreshDeg = 15.0
    private val pitchThreshUpDeg = 12.0   // lebih sensitif ke atas
    private val pitchThreshDownDeg = 15.0
    private val rollThreshDeg = 15.0
    private val hystDeg = 3.0

    private var currentCameraIndex = CameraBridgeViewBase.CAMERA_ID_FRONT
    private var mirrorFrontYaw = true  // set false jika tidak ingin pembalikan yaw di kamera depan
    private var lastValidPose: Triple<Double,Double,Double>? = null
    private val showDebugFailReason = true
    // Pembalikan manual sumbu jika arah terasa terbalik
    private var invertPitchAxis = true
    private var invertYawAxis = true
    // Deteksi pusat yang lebih stabil
    private var centerHoldFrames = 0
    private val centerHoldNeeded = 4

    // Unlock-by-head-moves state
    private val unlockPattern = arrayOf("ATAS", "KANAN", "KIRI", "BAWAH")
    private var unlockEnabled = false
    private var unlockProgress = 0
    // Simpel: tidak ada timeout/neutral gating untuk permintaan user
    private var unlockBtn: Button? = null
    private var recalBtn: Button? = null

    private val permissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            permissionGranted = granted
            if (granted) enableCameraView() else Log.e(TAG, "Camera permission denied")
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        initPrimaryCameraView()
        addSwitchButton()
    addUnlockButton()
    addRecalibrateButton()

        OpenCVLoader.initLocal()
        prepareModel()
        checkPermissionThenStart()

        handler.postDelayed({
            if (!started) fallbackToCamera1()
        }, 2000)
    }

    private fun initPrimaryCameraView() {
        cameraView = findViewById(R.id.camera_view)
        usingCamera2 = true
    }

    private fun addSwitchButton() {
        val root = findViewById<ViewGroup>(android.R.id.content)
        val btn = Button(this).apply {
            text = "SWITCH"
            alpha = 0.6f
            setOnClickListener {
                currentCameraIndex =
                    if (currentCameraIndex == CameraBridgeViewBase.CAMERA_ID_BACK)
                        CameraBridgeViewBase.CAMERA_ID_FRONT else CameraBridgeViewBase.CAMERA_ID_BACK
                resetCalibration()
                disableCameraView()
                enableCameraView()
            }
        }
        val params = ViewGroup.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT,
            ViewGroup.LayoutParams.WRAP_CONTENT
        )
        root.addView(btn, params)
        btn.post {
            btn.x = root.width - btn.width - 24f
            btn.y = 24f
        }
    }

    private fun checkPermissionThenStart() {
        val granted = ContextCompat.checkSelfPermission(
            this, Manifest.permission.CAMERA
        ) == PackageManager.PERMISSION_GRANTED
        permissionGranted = granted
        if (granted) enableCameraView() else permissionLauncher.launch(Manifest.permission.CAMERA)
    }

    private fun enableCameraView() {
        val v = cameraView ?: return
        if (!permissionGranted) return
        v.visibility = SurfaceView.VISIBLE
        v.setCameraPermissionGranted()
        v.setCameraIndex(currentCameraIndex)
        v.setCvCameraViewListener(this)
        v.setMaxFrameSize(1280, 720)
        v.enableView()
    }

    private fun disableCameraView() {
        try { cameraView?.disableView() } catch (_: Exception) {}
    }

    private fun fallbackToCamera1() {
        if (!usingCamera2) return
        val root = findViewById<ViewGroup>(android.R.id.content)
        root.removeAllViews()
        val cam1 = JavaCameraView(this, currentCameraIndex)
        cam1.layoutParams = ViewGroup.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT
        )
        root.addView(cam1)
        addSwitchButton()
        addUnlockButton()
        addRecalibrateButton()
        cameraView = cam1
        usingCamera2 = false
        enableCameraView()
    }

    private fun prepareModel() {
        val out = File(cacheDir, MODEL_NAME)
        if (!out.exists() || out.length() == 0L) {
            try {
                assets.open(MODEL_NAME).use { input ->
                    out.outputStream().use { output -> input.copyTo(output) }
                }
            } catch (e: Exception) {
                Log.e(TAG, "Model copy error: ${e.message}")
            }
        }
        modelPath = out.absolutePath
    }

    private fun initDetector(w: Int, h: Int) {
        if (faceDetector == null && modelPath.isNotEmpty()) {
            faceDetector = FaceDetectorYN.create(
                modelPath,
                "",
                Size(INPUT_W, INPUT_H),
                0.85f,   // samakan threshold default Python
                0.3f,
                5000
            )
        }
        faceDetector?.setInputSize(Size(w.toDouble(), h.toDouble()))
    }

    private fun resetCalibration() {
        sumPitch = 0.0; sumYaw = 0.0; sumRoll = 0.0
        calibCount = 0
        calibrated = false
        smPitch = 0.0; smYaw = 0.0; smRoll = 0.0
        lastDir = "TENGAH"
    }

    override fun onCameraViewStarted(width: Int, height: Int) {
        started = true
        frameW = width; frameH = height
        initDetector(width, height)
        resetCalibration()
    }

    override fun onCameraViewStopped() {}

    override fun onCameraFrame(inputFrame: CameraBridgeViewBase.CvCameraViewFrame): Mat {
        frameCount++
        val frameStartNs = SystemClock.elapsedRealtimeNanos()
        val rgba = inputFrame.rgba()
        // Mirror only the camera input for front camera (selfie view), overlays drawn after this stay non-mirrored
        if (currentCameraIndex == CameraBridgeViewBase.CAMERA_ID_FRONT) {
            Core.flip(rgba, rgba, 1)
        }
        val det = faceDetector ?: return finishFrameTiming(frameStartNs, rgba)

        det.setInputSize(Size(rgba.cols().toDouble(), rgba.rows().toDouble()))
        if (frameCount % DETECT_INTERVAL != 0L) return finishFrameTiming(frameStartNs, rgba)

        val bgr = Mat()
        Imgproc.cvtColor(rgba, bgr, Imgproc.COLOR_RGBA2BGR)

        val faces = Mat()
        try {
            det.detect(bgr, faces)
        } catch (e: Exception) {
            overlay(rgba, "Detect error", 30, 110, Scalar(0.0,0.0,255.0,255.0))
            bgr.release(); faces.release()
            return finishFrameTiming(frameStartNs, rgba)
        }

        if (faces.empty()) {
            overlay(rgba, if (calibrated) "No face" else "No face (calib...)",
                30, 110, Scalar(255.0,255.0,255.0,255.0))
            faces.release(); bgr.release()
            return finishFrameTiming(frameStartNs, rgba)
        }

        // pilih wajah terbesar
        var best = 0
        var bestArea = 0.0
        for (i in 0 until faces.rows()) {
            val w = faces.get(i,2)[0]; val h = faces.get(i,3)[0]
            val area = w * h
            if (area > bestArea) { bestArea = area; best = i }
        }

        val row = faces.row(best)
        val x = row.get(0,0)[0]
        val y = row.get(0,1)[0]
        val w = row.get(0,2)[0]
        val h = row.get(0,3)[0]
        Imgproc.rectangle(rgba, Point(x,y), Point(x+w, y+h), Scalar(0.0,255.0,0.0,255.0), 2)

        // Landmark order from YuNet: left_eye, right_eye, nose, left_mouth, right_mouth
        val rawLandmarks = ArrayList<Point>(5)
        var off = 4
        for (j in 0 until 5) {
            val lx = row.get(0, off)[0]; off++
            val ly = row.get(0, off)[0]; off++
            rawLandmarks.add(Point(lx, ly))
        }
        rawLandmarks.forEach { Imgproc.circle(rgba, it, 2, Scalar(0.0,0.0,255.0,255.0), -1) }

        // Reorder to Python model_points order: right_eye, left_eye, nose, right_mouth, left_mouth
        val leftEye = rawLandmarks[0]
        val rightEye = rawLandmarks[1]
        val nose = rawLandmarks[2]
        val leftMouth = rawLandmarks[3]
        val rightMouth = rawLandmarks[4]

        val ordered = listOf(
            rightEye,    // right eye
            leftEye,     // left eye
            nose,        // nose
            rightMouth,  // right mouth
            leftMouth    // left mouth
        )

        val pose = solvePnP_PythonStyle(ordered)
        if (pose != null) {
            var (pitch, yaw, roll) = pose  // pitch(X), yaw(Y), roll(Z) degrees

            // Optional flip yaw if using front camera + mirrored preview
            if (currentCameraIndex == CameraBridgeViewBase.CAMERA_ID_FRONT && mirrorFrontYaw) {
                yaw = -yaw
            }

            // Smoothing
            smPitch = alpha * pitch + (1 - alpha) * smPitch
            smYaw = alpha * yaw + (1 - alpha) * smYaw
            smRoll = alpha * roll + (1 - alpha) * smRoll

            // Calibration (offset removal)
            if (!calibrated) {
                sumPitch += smPitch
                sumYaw += smYaw
                sumRoll += smRoll
                calibCount++
                overlay(rgba, "Calib ${calibCount}/$CALIB_FRAMES", 30, 110, Scalar(0.0,255.0,255.0,255.0))
                if (calibCount >= CALIB_FRAMES) {
                    baselinePitch = sumPitch / calibCount
                    baselineYaw = sumYaw / calibCount
                    baselineRoll = sumRoll / calibCount
                    calibrated = true
                }
            } else {
                val adjPitch = smPitch - baselinePitch
                val adjYaw = smYaw - baselineYaw
                val adjRoll = smRoll - baselineRoll

                overlay(rgba, "Pitch ${fmt(adjPitch)} Yaw ${fmt(adjYaw)} Roll ${fmt(adjRoll)}",
                    30, 110, Scalar(0.0,255.0,255.0,255.0))

                val dir = classify(adjPitch, adjYaw, adjRoll)
                val disp = maybeSwapLeftRight(dir)
                overlay(rgba, disp, 30, 150, Scalar(255.0,0.0,255.0,255.0))
                // Process unlock sequence if enabled
                processUnlock(disp, rgba)
            }
            lastValidPose = pose
        } else {
            // Jika pose gagal tapi kita punya pose terakhir yang masih relevan, gunakan sementara (temporal hold)
            val lv = lastValidPose
            if (lv != null && calibrated) {
                val (p,yaw,roll) = lv
                overlay(rgba, "Hold (last pose)", 30, 110, Scalar(0.0,180.0,255.0,255.0))
                val adjPitch = p - baselinePitch
                val adjYaw = yaw - baselineYaw
                val adjRoll = roll - baselineRoll
                val dir = classify(adjPitch, adjYaw, adjRoll)
                val disp = maybeSwapLeftRight(dir)
                overlay(rgba, disp, 30, 150, Scalar(255.0,128.0,0.0,255.0))
                processUnlock(disp, rgba)
            } else {
                overlay(rgba, "PnP fail/skip", 30, 110, Scalar(0.0,128.0,255.0,255.0))
                if (showDebugFailReason) {
                    overlay(rgba, lastFailReason, 30, 150, Scalar(0.0,200.0,255.0,255.0))
                }
            }
        }

        faces.release()
        bgr.release()

        return finishFrameTiming(frameStartNs, rgba)
    }

    private fun finishFrameTiming(startNs: Long, rgba: Mat): Mat {
        val elapsedMs = (SystemClock.elapsedRealtimeNanos() - startNs) / 1_000_000.0
        lastProcMs = elapsedMs
        avgProcMs = if (avgProcMs.isNaN()) elapsedMs else procAlpha * elapsedMs + (1 - procAlpha) * avgProcMs
        val fps = if (elapsedMs > 0.0) 1000.0 / elapsedMs else 0.0
        lastFps = fps
        avgFps = if (avgFps.isNaN()) fps else procAlpha * fps + (1 - procAlpha) * avgFps
        val summary = "Time ${fmt(lastProcMs)}ms | Avg ${fmt(avgProcMs)}ms | FPS ${fmt(avgFps)}"
        overlay(rgba, summary, 30, 30, Scalar(255.0,255.0,0.0,255.0))
        val lastGflops = if (elapsedMs > 0.0) YUNET_GFLOPS * (1000.0 / elapsedMs) else 0.0
        val avgGflops = if (!avgProcMs.isNaN() && avgProcMs > 0.0) YUNET_GFLOPS * (1000.0 / avgProcMs) else 0.0
        val flopsLine = "GFLOPs/inf ${fmt2(YUNET_GFLOPS)} | Thr ${fmt2(lastGflops)} | AvgThr ${fmt2(avgGflops)}"
        overlay(rgba, flopsLine, 30, 60, Scalar(200.0,255.0,0.0,255.0))
        return rgba
    }

    // Model points persis seperti Python
    private var lastFailReason: String = ""
    private fun solvePnP_PythonStyle(pts: List<Point>): Triple<Double,Double,Double>? {
        if (pts.size != 5) return null

        // Corresponding to (right eye, left eye, nose, right mouth, left mouth)
        val modelPoints = MatOfPoint3f(
            Point3(-30.0, 35.0, -30.0),  // right eye
            Point3( 30.0, 35.0, -30.0),  // left eye
            Point3(  0.0,  0.0,   0.0),  // nose
            Point3(-25.0, -30.0, -20.0), // right mouth
            Point3( 25.0, -30.0, -20.0)  // left mouth
        )

        val imagePoints = MatOfPoint2f(
            pts[0], pts[1], pts[2], pts[3], pts[4]
        )

        val f = frameW.toDouble()
        val cx = frameW / 2.0
        val cy = frameH / 2.0
        val cameraMatrix = Mat(3,3, CvType.CV_64F)
        cameraMatrix.put(
            0,0,
            f, 0.0, cx,
            0.0, f, cy,
            0.0, 0.0, 1.0
        )
        // Distortion coefficients: gunakan MatOfDouble dengan 4 nilai nol (sama seperti numpy zeros(4,1))
        val distCoeffs = MatOfDouble(0.0, 0.0, 0.0, 0.0)

    val rvec = Mat()
    val tvec = Mat()
    var swapped: MatOfPoint2f? = null
    return try {
            // 1. Guard ukuran minimal (turunkan threshold agar tidak terlalu agresif)
            val eyeDist = kotlin.math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y)
            if (eyeDist < 8.0) {
                lastFailReason = "eyeDist<$eyeDist"
                return null
            }

            val flagsSequence = intArrayOf(
                Calib3d.SOLVEPNP_ITERATIVE,
                Calib3d.SOLVEPNP_EPNP,
                Calib3d.SOLVEPNP_AP3P,
                Calib3d.SOLVEPNP_P3P
            )
            // Coba dua ordering: original (R,L, Nose, RM, LM) dan swapped eyes (L,R,...)
            swapped = MatOfPoint2f(pts[1], pts[0], pts[2], pts[3], pts[4])
            val imageVariants = arrayOf(imagePoints, swapped!!)

            var success = false
            loop@ for (imgPts in imageVariants) {
                for (flag in flagsSequence) {
                    val ok = try {
                        Calib3d.solvePnP(
                            modelPoints,
                            imgPts,
                            cameraMatrix,
                            distCoeffs,
                            rvec,
                            tvec,
                            false,
                            flag
                        )
                    } catch (e: Exception) { false }
                    if (ok) {
                        success = true
                        break@loop
                    }
                }
            }

            if (!success) {
                lastFailReason = "all flags failed"
                return null
            }

            try { Calib3d.solvePnPRefineLM(modelPoints, imagePoints, cameraMatrix, distCoeffs, rvec, tvec) } catch (_: Exception) {}

            val angles = rvecToEulerPython(rvec)
            lastFailReason = "" // clear
            Triple(angles[0], angles[1], angles[2])
        } catch (e: Exception) {
            lastFailReason = "exception:${e.message}"
            Log.e(TAG, "solvePnP error: ${e.message}")
            null
        } finally {
            swapped?.release()
            cameraMatrix.release()
            distCoeffs.release()
            rvec.release()
            tvec.release()
        }
    }

    // Replikasi rotationMatrixToEulerAngles Python -> (pitch, yaw, roll)
    private fun rvecToEulerPython(rvec: Mat): DoubleArray {
        val R = Mat()
        Calib3d.Rodrigues(rvec, R)
        val r00 = R.get(0,0)[0]; val r01 = R.get(0,1)[0]; val r02 = R.get(0,2)[0]
        val r10 = R.get(1,0)[0]; val r11 = R.get(1,1)[0]; val r12 = R.get(1,2)[0]
        val r20 = R.get(2,0)[0]; val r21 = R.get(2,1)[0]; val r22 = R.get(2,2)[0]

        val sy = sqrt(r00 * r00 + r10 * r10)
        val singular = sy < 1e-6
        val pitch: Double
        val yaw: Double
        val roll: Double
        if (!singular) {
            pitch = Math.toDegrees(atan2(r21, r22))    // X
            yaw   = Math.toDegrees(atan2(-r20, sy))    // Y
            roll  = Math.toDegrees(atan2(r10, r00))    // Z
        } else {
            pitch = Math.toDegrees(atan2(-r12, r11))
            yaw   = Math.toDegrees(atan2(-r20, sy))
            roll  = 0.0
        }
        R.release()
        return doubleArrayOf(pitch, yaw, roll)
    }

    private fun classify(pitch: Double, yaw: Double, roll: Double): String {
        // Terapkan pembalikan sumbu bila diperlukan
        val p = if (invertPitchAxis) -pitch else pitch
        val y = if (invertYawAxis) -yaw else yaw
        val r = roll

        // Deadband pusat diperbesar agar mudah masuk TENGAH
        val centerPitchUp = pitchThreshUpDeg * 0.6
        val centerPitchDown = pitchThreshDownDeg * 0.6
        val centerYaw = yawThreshDeg * 0.6
        val centerRoll = rollThreshDeg * 0.5

        val cand = when {
            p > pitchThreshUpDeg -> "ATAS"          // setelah dibalik: melihat ke atas menghasilkan pitch negatif di awal kasus user
            p < -pitchThreshDownDeg -> "BAWAH"
            y > yawThreshDeg -> "KANAN"
            y < -yawThreshDeg -> "KIRI"
            r > rollThreshDeg -> "MIRING KANAN"
            r < -rollThreshDeg -> "MIRING KIRI"
            else -> "TENGAH"
        }

        if (cand == "TENGAH") {
            val inPitch = p < centerPitchUp && p > -centerPitchDown
            val inYaw = abs(y) < centerYaw
            val inRoll = abs(r) < centerRoll
            if (inPitch && inYaw && inRoll) {
                centerHoldFrames++
                if (centerHoldFrames >= centerHoldNeeded) {
                    lastDir = "TENGAH"
                }
            } else {
                // keluar dari band pusat
                centerHoldFrames = 0
            }
        } else {
            centerHoldFrames = 0
            lastDir = cand
        }
        return lastDir
    }

    private fun overlay(img: Mat, text: String, x: Int, y: Int, color: Scalar) {
        Imgproc.putText(
            img, text, Point(x.toDouble(), y.toDouble()),
            Imgproc.FONT_HERSHEY_SIMPLEX, 0.8, color, 2
        )
    }

    // UI: button to start/cancel unlock listening
    private fun addUnlockButton() {
        val root = findViewById<ViewGroup>(android.R.id.content)
        val btn = Button(this).apply {
            text = "BUKA PASSWORD?"
            alpha = 0.6f
            setOnClickListener {
                if (!unlockEnabled) startUnlockMode() else cancelUnlockMode()
            }
        }
        val params = ViewGroup.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT,
            ViewGroup.LayoutParams.WRAP_CONTENT
        )
        root.addView(btn, params)
        btn.post {
            btn.x = 24f
            btn.y = 24f
        }
        unlockBtn = btn
    }

    private fun addRecalibrateButton() {
        val root = findViewById<ViewGroup>(android.R.id.content)
        recalBtn?.let { existing ->
            (existing.parent as? ViewGroup)?.removeView(existing)
        }
        val btn = Button(this).apply {
            text = "KALIBRASI ULANG"
            alpha = 0.6f
            setOnClickListener {
                resetCalibration()
                handler.post { Toast.makeText(this@MainActivity, "Kalibrasi di-reset", Toast.LENGTH_SHORT).show() }
            }
        }
        val params = ViewGroup.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT,
            ViewGroup.LayoutParams.WRAP_CONTENT
        )
        root.addView(btn, params)
        btn.post {
            btn.x = 24f
            val spacing = 24f
            val baseY = unlockBtn?.let { it.y + it.height + spacing } ?: (24f + btn.height + spacing)
            btn.y = max(baseY, spacing * 3)
        }
        recalBtn = btn
    }

    private fun startUnlockMode() {
        unlockEnabled = true
        unlockProgress = 0
    handler.post { unlockBtn?.text = "BATAL" }
    }

    private fun cancelUnlockMode() {
        unlockEnabled = false
    handler.post { unlockBtn?.text = "BUKA PASSWORD?" }
    }

    // Handle head-move sequence; dir should be swapped for front camera already
    private fun processUnlock(dir: String, rgba: Mat) {
        if (!unlockEnabled) return
        val expected = unlockPattern[unlockProgress]

        // Show guidance
        overlay(rgba, "Urutan ${unlockProgress}/${unlockPattern.size} -> $expected", 30, 190, Scalar(0.0,255.0,255.0,255.0))

        if (dir == "TENGAH") return

        // Ignore tilt directions; only four cardinals count
        val isCardinal = dir == "ATAS" || dir == "BAWAH" || dir == "KANAN" || dir == "KIRI"
        if (!isCardinal) return

        if (dir == expected) {
            unlockProgress += 1

            // Progress overlay
            overlay(rgba, "Benar: $dir (${unlockProgress}/${unlockPattern.size})", 30, 220, Scalar(0.0,255.0,0.0,255.0))

            if (unlockProgress >= unlockPattern.size) {
                overlay(rgba, "TERBUKA!", 30, 250, Scalar(0.0,255.0,0.0,255.0))
                handler.post {
                    Toast.makeText(this, "Kunci terbuka", Toast.LENGTH_SHORT).show()
                }
                cancelUnlockMode()
            }
        } else {
            // Salah arah diabaikan saja; tunggu sampai arah yang diharapkan muncul
        }
    }

    // Swap left/right labels for front camera to match mirrored view
    private fun maybeSwapLeftRight(dir: String): String {
        if (currentCameraIndex != CameraBridgeViewBase.CAMERA_ID_FRONT) return dir
        return when (dir) {
            "KANAN" -> "KIRI"
            "KIRI" -> "KANAN"
            "MIRING KANAN" -> "MIRING KIRI"
            "MIRING KIRI" -> "MIRING KANAN"
            else -> dir
        }
    }

    private fun fmt(v: Double) = String.format("%.1f", v)
    private fun fmt2(v: Double) = String.format("%.2f", v)

    override fun onResume() {
        super.onResume()
        if (permissionGranted) cameraView?.enableView()
    }

    override fun onPause() {
        super.onPause()
        disableCameraView()
    }

    override fun onDestroy() {
        super.onDestroy()
        disableCameraView()
        faceDetector = null
    }
}