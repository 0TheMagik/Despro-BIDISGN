package com.despro.bidisign

import android.content.Context
import android.graphics.Bitmap
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker

data class LandmarkFrame(
    val features: FloatArray,
    val handCount: Int,
)

class HandLandmarkerProcessor(context: Context) : AutoCloseable {
    private val landmarker: HandLandmarker

    init {
        val baseOptions = BaseOptions.builder()
            .setModelAssetPath("hand_landmarker.task")
            .build()
        val options = HandLandmarker.HandLandmarkerOptions.builder()
            .setBaseOptions(baseOptions)
            .setRunningMode(RunningMode.VIDEO)
            .setNumHands(2)
            .build()
        landmarker = HandLandmarker.createFromOptions(context, options)
    }

    fun process(bitmap: Bitmap, timestampMs: Long): LandmarkFrame {
        val result = landmarker.detectForVideo(
            BitmapImageBuilder(bitmap).build(),
            timestampMs,
        )
        val features = FloatArray(FEATURE_COUNT)
        val hands = result.landmarks().take(MAX_HANDS)

        hands.forEachIndexed { handIndex, landmarks ->
            landmarks.take(LANDMARKS_PER_HAND).forEachIndexed { landmarkIndex, landmark ->
                val offset = handIndex * FEATURES_PER_HAND + landmarkIndex * COORDINATES_PER_LANDMARK
                features[offset] = landmark.x()
                features[offset + 1] = landmark.y()
                features[offset + 2] = landmark.z()
            }
        }

        return LandmarkFrame(features, hands.size)
    }

    override fun close() {
        landmarker.close()
    }

    private companion object {
        const val MAX_HANDS = 2
        const val LANDMARKS_PER_HAND = 21
        const val COORDINATES_PER_LANDMARK = 3
        const val FEATURES_PER_HAND = LANDMARKS_PER_HAND * COORDINATES_PER_LANDMARK
        const val FEATURE_COUNT = MAX_HANDS * FEATURES_PER_HAND
    }
}
