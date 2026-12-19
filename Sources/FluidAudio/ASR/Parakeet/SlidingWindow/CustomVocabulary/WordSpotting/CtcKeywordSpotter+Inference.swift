import Accelerate
import CoreML
import CoreVideo
import Foundation

/// CoreML inference pipeline for CTC keyword spotting.
///
/// Handles audio preprocessing, mel spectrogram computation, encoder inference,
/// and log-probability extraction from CTC model outputs.
extension CtcKeywordSpotter {

    // MARK: - Log Probability Computation

    func computeLogProbs(for audioSamples: [Float]) async throws -> CtcLogProbResult {
        guard !audioSamples.isEmpty else {
            return CtcLogProbResult(
                logProbs: [], frameDuration: 0, totalFrames: 0, audioSamplesUsed: 0)
        }

        // For audio longer than model limit, use chunked processing
        if audioSamples.count > maxModelSamples {
            return try await computeLogProbsChunked(audioSamples: audioSamples)
        }

        // Use staged models (mel spectrogram + encoder) for short audio
        return try await computeWithStagedModels(audioSamples: audioSamples)
    }

    /// Process long audio in chunks with overlap, concatenating log-probs.
    ///
    /// Algorithm:
    /// 1. Split audio into chunks of maxModelSamples with chunkOverlapSamples overlap
    /// 2. Run CTC inference on each chunk
    /// 3. Concatenate log-probs, averaging overlapping frames
    private func computeLogProbsChunked(audioSamples: [Float]) async throws -> CtcLogProbResult {
        let totalSamples = audioSamples.count
        let chunkSize = maxModelSamples
        let overlap = chunkOverlapSamples
        let stride = chunkSize - overlap

        // Calculate number of chunks needed
        var chunks: [(start: Int, end: Int)] = []
        var start = 0
        while start < totalSamples {
            let end = min(start + chunkSize, totalSamples)
            chunks.append((start: start, end: end))
            if end >= totalSamples { break }
            start += stride
        }

        if debugMode {
            logger.debug("=== Chunked CTC Processing ===")
            logger.debug(
                "Total samples: \(totalSamples) (\(String(format: "%.2f", Double(totalSamples) / Double(sampleRate)))s)"
            )
            logger.debug("Chunk size: \(chunkSize), overlap: \(overlap), stride: \(stride)")
            logger.debug("Number of chunks: \(chunks.count)")
        }

        // Process each chunk
        var chunkResults: [CtcLogProbResult] = []
        for (idx, chunk) in chunks.enumerated() {
            let chunkAudio = Array(audioSamples[chunk.start..<chunk.end])

            if debugMode {
                let startTime = Double(chunk.start) / Double(sampleRate)
                let endTime = Double(chunk.end) / Double(sampleRate)
                logger.debug(
                    "  Chunk \(idx + 1)/\(chunks.count): samples [\(chunk.start)-\(chunk.end)] = [\(String(format: "%.2f", startTime))-\(String(format: "%.2f", endTime))s]"
                )
            }

            let result = try await computeWithStagedModels(audioSamples: chunkAudio)
            chunkResults.append(result)

            if debugMode {
                logger.debug(
                    "    -> \(result.totalFrames) frames, frameDuration=\(String(format: "%.4f", result.frameDuration))s"
                )
            }
        }

        guard !chunkResults.isEmpty else {
            return CtcLogProbResult(
                logProbs: [], frameDuration: 0, totalFrames: 0, audioSamplesUsed: 0)
        }

        // Use frame duration from first chunk (should be consistent)
        let frameDuration = chunkResults[0].frameDuration
        guard frameDuration > 0 else {
            return CtcLogProbResult(
                logProbs: [], frameDuration: 0, totalFrames: 0, audioSamplesUsed: 0)
        }

        // Calculate overlap in frames
        let overlapFrames = Int(Double(overlap) / Double(sampleRate) / frameDuration)

        // Concatenate log-probs with overlap averaging
        var concatenatedLogProbs: [[Float]] = []

        for (chunkIdx, result) in chunkResults.enumerated() {
            let logProbs = result.logProbs
            guard !logProbs.isEmpty else { continue }

            if chunkIdx == 0 {
                // First chunk: take all frames
                concatenatedLogProbs.append(contentsOf: logProbs)
            } else {
                // Subsequent chunks: average overlap region, then append non-overlapping part
                let overlapCount = min(overlapFrames, concatenatedLogProbs.count, logProbs.count)

                if overlapCount > 0 {
                    // Average the overlapping frames
                    let existingStart = concatenatedLogProbs.count - overlapCount
                    for i in 0..<overlapCount {
                        let existingIdx = existingStart + i
                        let newFrame = logProbs[i]
                        let existingFrame = concatenatedLogProbs[existingIdx]

                        // Element-wise average of log-probs
                        var averaged = [Float](repeating: 0, count: existingFrame.count)
                        for v in 0..<existingFrame.count {
                            averaged[v] = (existingFrame[v] + newFrame[v]) / 2.0
                        }
                        concatenatedLogProbs[existingIdx] = averaged
                    }
                }

                // Append non-overlapping frames from this chunk
                if overlapCount < logProbs.count {
                    concatenatedLogProbs.append(contentsOf: logProbs.suffix(from: overlapCount))
                }
            }
        }

        if debugMode {
            logger.debug("Concatenated: \(concatenatedLogProbs.count) total frames")
            logger.debug("Overlap frames averaged: \(overlapFrames) per boundary")
            logger.debug("==============================")
        }

        return CtcLogProbResult(
            logProbs: concatenatedLogProbs,
            frameDuration: frameDuration,
            totalFrames: concatenatedLogProbs.count,
            audioSamplesUsed: totalSamples
        )
    }

    // MARK: - Staged Model Inference

    private func computeWithStagedModels(audioSamples: [Float]) async throws -> CtcLogProbResult {
        // Prepare fixed-length audio input expected by MelSpectrogram.
        let (audioInput, clampedCount) = try prepareAudioArray(audioSamples)
        let melInput = try makeAudioFeatureProvider(array: audioInput, length: clampedCount)

        let melModel = models.melSpectrogram
        let encoderModel = models.encoder

        let melOutput = try await melModel.compatPrediction(
            from: melInput,
            options: predictionOptions
        )

        guard let melFeatures = melOutput.featureValue(for: "melspectrogram_features")?.multiArrayValue else {
            throw ASRError.processingFailed("Missing melspectrogram_features from CTC MelSpectrogram model")
        }

        // Prefer explicit mel_length; otherwise infer from shape (frames axis).
        var melLengthValue =
            melOutput.featureValue(for: "mel_length")?.multiArrayValue?[0].intValue
            ?? melFeatures.shape.last?.intValue
        if melFeatures.shape.count == 4 {
            melLengthValue = melFeatures.shape[2].intValue
        }

        if debugMode {
            logger.debug(
                "Mel features shape: \(melFeatures.shape), mel_length: \(melLengthValue.map(String.init) ?? "nil")")
        }

        // Build encoder input (mel features + length placeholder).
        let encoderInput = try makeEncoderInput(melFeatures: melFeatures, melLength: melLengthValue)

        // Run AudioEncoder to obtain CTC logits.
        let encoderOutput = try await encoderModel.compatPrediction(
            from: encoderInput,
            options: predictionOptions
        )

        // Check which output is available
        let hasRaw = encoderOutput.featureValue(for: "ctc_head_raw_output")?.multiArrayValue != nil
        let hasSoftmax = encoderOutput.featureValue(for: "ctc_head_output")?.multiArrayValue != nil

        if debugMode {
            logger.debug("CTC outputs available: ctc_head_raw_output=\(hasRaw), ctc_head_output=\(hasSoftmax)")
        }

        // Use ctc_head_raw_output (raw logits), NOT ctc_head_output (which contains post-softmax probabilities)
        // From debugging: ctc_head_output produces nonsense scores when passed through log-softmax again
        let ctcRaw =
            encoderOutput.featureValue(for: "ctc_head_raw_output")?.multiArrayValue
            ?? encoderOutput.featureValue(for: "ctc_head_output")?.multiArrayValue

        guard let ctcRaw else {
            throw ASRError.processingFailed(
                "Missing CTC head output from encoder model (expected ctc_head_raw_output or ctc_head_output)"
            )
        }

        if debugMode {
            logger.debug("CTC raw output shape: \(ctcRaw.shape)")
            let usedOutput = hasRaw ? "ctc_head_raw_output (raw logits)" : "ctc_head_output (post-softmax)"
            logger.debug("Using output: \(usedOutput)")
        }

        // Convert logits -> log-probabilities and trim padding frames.
        // Apply temperature scaling (CTC_TEMPERATURE) and blank bias (BLANK_BIAS)
        let allLogProbs = try makeLogProbs(from: ctcRaw, temperature: temperature, blankBias: blankBias)
        let trimmed = trimLogProbs(allLogProbs, audioSampleCount: clampedCount)
        let frameCount = trimmed.count

        if debugMode {
            logger.debug(
                "Log-probs: \(trimmed.count) frames (total: \(allLogProbs.count)), vocab size: \(trimmed.first?.count ?? 0)"
            )
        }

        let frameDuration =
            frameCount > 0
            ? Double(clampedCount) / Double(frameCount) / Double(sampleRate)
            : 0

        return CtcLogProbResult(
            logProbs: trimmed,
            frameDuration: frameDuration,
            totalFrames: frameCount,
            audioSamplesUsed: clampedCount
        )
    }

    // MARK: - Audio Preparation

    private struct AudioInputLayout {
        let dataType: MLMultiArrayDataType
        let sampleCount: Int
        let requiredBytes: Int
    }

    private struct CtcOutputLayout {
        let dataType: MLMultiArrayDataType
        let timeSteps: Int
        let vocabSize: Int
        let timeStride: Int
        let vocabStride: Int
        let requiredBytes: Int
    }

    private func prepareAudioArray(_ audioSamples: [Float]) throws -> (MLMultiArray, Int) {
        let clampedCount = min(audioSamples.count, maxModelSamples)

        // Detect expected input rank and data type from the MelSpectrogram model's 'audio' feature description.
        // Canary-1b-v2 expects rank 1 [samples], parakeet-ctc-0.6b expects rank 2 [1, samples].
        let melModel = models.melSpectrogram
        guard let audioDesc = melModel.modelDescription.inputDescriptionsByName["audio"],
            let constraint = audioDesc.multiArrayConstraint
        else {
            throw ASRError.processingFailed(
                "Missing multi-array constraint for 'audio' input in CTC MelSpectrogram model")
        }

        let expectedRank = constraint.shape.count
        guard expectedRank == 1 || expectedRank == 2 else {
            throw ASRError.processingFailed("Unsupported CTC audio input rank: \(constraint.shape)")
        }
        if expectedRank == 2 {
            let batchDim = constraint.shape[0].intValue
            guard batchDim <= 0 || batchDim == 1 else {
                throw ASRError.processingFailed("Unsupported CTC audio input batch shape: \(constraint.shape)")
            }
        }
        let sampleDim = constraint.shape[expectedRank - 1].intValue
        guard sampleDim <= 0 || sampleDim == maxModelSamples else {
            throw ASRError.processingFailed(
                "Unsupported CTC audio input sample length \(sampleDim) (expected \(maxModelSamples))")
        }

        let dataType = constraint.dataType
        guard dataType == .float16 || dataType == .float32 else {
            throw ASRError.processingFailed("Unsupported CTC audio input data type: \(dataType.rawValue)")
        }

        let array: MLMultiArray
        if expectedRank == 2 {
            // Rank 2: [1, maxSamples]
            array = try MLMultiArray(shape: [1, NSNumber(value: maxModelSamples)], dataType: dataType)
        } else {
            // Rank 1: [maxSamples]
            array = try MLMultiArray(shape: [NSNumber(value: maxModelSamples)], dataType: dataType)
        }

        try Self.writeAudioSamples(audioSamples, into: array, validSampleCount: clampedCount)

        if debugMode {
            let midpoint = clampedCount / 2
            var sampleVals: [String] = []
            for i in midpoint..<min(midpoint + 5, clampedCount) {
                sampleVals.append(String(format: "%.4f", audioSamples[i]))
            }
            let absMax = audioSamples.prefix(clampedCount).map { abs($0) }.max() ?? 0
            let mean = audioSamples.prefix(clampedCount).reduce(0.0, +) / Float(clampedCount)
            let statsText = String(
                format: "  Audio input: count=%d/%d, abs_max=%.4f, mean=%.6f",
                clampedCount, maxModelSamples, absMax, mean)
            logger.debug("\(statsText)")
            logger.debug("  mid_5=[\(sampleVals.joined(separator: ", "))]")
        }

        return (array, clampedCount)
    }

    static func writeAudioSamples(
        _ audioSamples: [Float],
        into array: MLMultiArray,
        validSampleCount: Int
    ) throws {
        let shape = array.shape.map(\.intValue)
        let preLayout = try validateAudioInputLayout(
            shape: shape,
            strides: array.strides.map(\.intValue),
            dataType: array.dataType,
            elementCount: array.count
        )
        guard
            validSampleCount >= 0 && validSampleCount <= audioSamples.count
                && validSampleCount <= preLayout.sampleCount
        else {
            throw ASRError.processingFailed(
                "Invalid CTC audio sample count \(validSampleCount) for capacity \(preLayout.sampleCount) and source count \(audioSamples.count)"
            )
        }
        if let pixelBuffer = array.pixelBuffer {
            let availableBytes = CVPixelBufferGetDataSize(pixelBuffer)
            guard availableBytes >= preLayout.requiredBytes else {
                throw ASRError.processingFailed(
                    "CTC audio input pixel buffer is too small (\(availableBytes) < \(preLayout.requiredBytes) bytes)")
            }
        }
        guard preLayout.sampleCount > 0 else {
            return
        }

        try array.withUnsafeMutableBytes { rawBuffer, actualStrides in
            let layout = try validateAudioInputLayout(
                shape: shape,
                strides: actualStrides,
                dataType: array.dataType,
                elementCount: array.count
            )
            guard rawBuffer.count >= layout.requiredBytes, let baseAddress = rawBuffer.baseAddress else {
                throw ASRError.processingFailed(
                    "CTC audio input buffer is too small (\(rawBuffer.count) < \(layout.requiredBytes) bytes)")
            }
            let tailCount = layout.sampleCount - validSampleCount
            switch layout.dataType {
            case .float32:
                let destination = baseAddress.bindMemory(to: Float.self, capacity: layout.sampleCount)
                if validSampleCount > 0 {
                    audioSamples.withUnsafeBufferPointer { source in
                        guard let sourceBase = source.baseAddress else { return }
                        destination.update(from: sourceBase, count: validSampleCount)
                    }
                }
                if tailCount > 0 {
                    (destination + validSampleCount).update(repeating: 0, count: tailCount)
                }
            case .float16:
                let destination = baseAddress.bindMemory(to: UInt16.self, capacity: layout.sampleCount)
                if validSampleCount > 0 {
                    try audioSamples.withUnsafeBufferPointer { source in
                        guard let sourceBase = source.baseAddress else { return }
                        var sourceBuffer = vImage_Buffer(
                            data: UnsafeMutableRawPointer(mutating: sourceBase),
                            height: 1,
                            width: vImagePixelCount(validSampleCount),
                            rowBytes: validSampleCount * MemoryLayout<Float>.stride
                        )
                        var destBuffer = vImage_Buffer(
                            data: UnsafeMutableRawPointer(destination),
                            height: 1,
                            width: vImagePixelCount(validSampleCount),
                            rowBytes: validSampleCount * MemoryLayout<UInt16>.stride
                        )
                        let error = vImageConvert_PlanarFtoPlanar16F(&sourceBuffer, &destBuffer, 0)
                        guard error == kvImageNoError else {
                            throw ASRError.processingFailed(
                                "Failed to convert CTC audio input samples to Float16 (vImage error \(error))")
                        }
                    }
                }
                if tailCount > 0 {
                    (destination + validSampleCount).update(repeating: 0, count: tailCount)
                }
            default:
                throw ASRError.processingFailed("Unsupported CTC audio input data type: \(layout.dataType.rawValue)")
            }
        }
    }

    private static func validateAudioInputLayout(
        shape: [Int],
        strides: [Int],
        dataType: MLMultiArrayDataType,
        elementCount: Int
    ) throws -> AudioInputLayout {
        guard dataType == .float16 || dataType == .float32 else {
            throw ASRError.processingFailed("Unsupported CTC audio input data type: \(dataType.rawValue)")
        }
        guard shape.count == strides.count else {
            throw ASRError.processingFailed("CTC audio input shape/stride rank mismatch: \(shape) vs \(strides)")
        }
        guard shape.count == 1 || shape.count == 2 else {
            throw ASRError.processingFailed("Unsupported CTC audio input rank: \(shape)")
        }
        guard strides.allSatisfy({ $0 >= 0 }) else {
            throw ASRError.processingFailed("Negative CTC audio input stride: \(strides)")
        }

        let sampleCount: Int
        let sampleStride: Int
        if shape.count == 1 {
            sampleCount = shape[0]
            sampleStride = strides[0]
        } else {
            guard shape[0] == 1 else {
                throw ASRError.processingFailed("Unsupported CTC audio input batch shape: \(shape)")
            }
            sampleCount = shape[1]
            sampleStride = strides[1]
            guard sampleCount >= 0 && strides[0] >= sampleCount else {
                throw ASRError.processingFailed(
                    "Invalid CTC audio input batch stride \(strides[0]) for shape \(shape)")
            }
        }

        guard sampleCount >= 0 else {
            throw ASRError.processingFailed("Negative CTC audio input dimension: \(shape)")
        }
        if sampleCount > 0 {
            guard sampleStride == 1 else {
                throw ASRError.processingFailed(
                    "Unsupported CTC audio input sample stride \(sampleStride) for shape \(shape)")
            }
            guard elementCount >= sampleCount else {
                throw ASRError.processingFailed(
                    "CTC audio input element count \(elementCount) is smaller than sample count \(sampleCount)")
            }
        }

        let elementBytes = dataType == .float16 ? MemoryLayout<UInt16>.stride : MemoryLayout<Float>.stride
        let requiredBytes = sampleCount.multipliedReportingOverflow(by: elementBytes)
        guard !requiredBytes.overflow else {
            throw ASRError.processingFailed("CTC audio input byte size overflow for shape \(shape)")
        }

        return AudioInputLayout(
            dataType: dataType,
            sampleCount: sampleCount,
            requiredBytes: requiredBytes.partialValue
        )
    }

    private func makeAudioFeatureProvider(array: MLMultiArray, length: Int) throws -> MLFeatureProvider {
        let lengthArray = try MLMultiArray(shape: [1], dataType: .int32)
        lengthArray[0] = NSNumber(value: length)
        return try MLDictionaryFeatureProvider(dictionary: [
            "audio": MLFeatureValue(multiArray: array),
            "audio_length": MLFeatureValue(multiArray: lengthArray),
        ])
    }

    private func makeEncoderInput(melFeatures: MLMultiArray, melLength: Int?) throws -> MLFeatureProvider {
        // The encoder expects:
        // - "melspectrogram_features": passthrough from MelSpectrogram
        // - "mel_length": [1] int32 frame count
        // Some exports also require a dummy "input_1": [1,1,1,1] fp16 flag.
        let lengthValue = melLength ?? melFeatures.shape.last?.intValue ?? 0
        guard lengthValue > 0 else {
            throw ASRError.processingFailed("Invalid mel_length for CTC encoder input")
        }

        let lengthArray = try MLMultiArray(shape: [1], dataType: .int32)
        lengthArray[0] = NSNumber(value: lengthValue)

        var dict: [String: MLFeatureValue] = [
            "melspectrogram_features": MLFeatureValue(multiArray: melFeatures),
            "mel_length": MLFeatureValue(multiArray: lengthArray),
        ]

        // Optional placeholder accepted by some staged exports.
        if let input1 = try? MLMultiArray(shape: [1, 1, 1, 1], dataType: .float16) {
            input1[0] = 1
            dict["input_1"] = MLFeatureValue(multiArray: input1)
        }

        return try MLDictionaryFeatureProvider(dictionary: dict)
    }

    // MARK: - Log Probability Processing

    private func makeLogProbs(
        from ctcOutput: MLMultiArray,
        temperature: Float = 1.0,
        blankBias: Float = 0.0
    ) throws -> [[Float]] {
        try Self.makeLogProbs(
            from: ctcOutput,
            blankId: blankId,
            temperature: temperature,
            blankBias: blankBias
        )
    }

    static func makeLogProbs(
        from ctcOutput: MLMultiArray,
        blankId: Int,
        temperature: Float = 1.0,
        blankBias: Float = 0.0
    ) throws -> [[Float]] {
        let shape = ctcOutput.shape.map(\.intValue)
        let preLayout = try validateOutputLayout(
            shape: shape,
            strides: ctcOutput.strides.map(\.intValue),
            dataType: ctcOutput.dataType
        )
        if preLayout.vocabSize == 0 || preLayout.timeSteps == 0 {
            return []
        }
        if let pixelBuffer = ctcOutput.pixelBuffer {
            let availableBytes = CVPixelBufferGetDataSize(pixelBuffer)
            guard availableBytes >= preLayout.requiredBytes else {
                throw ASRError.processingFailed(
                    "CTC output pixel buffer is too small (\(availableBytes) < \(preLayout.requiredBytes) bytes)")
            }
        }

        let flatLogits = try readLogits(from: ctcOutput, shape: shape)
        let timeSteps = preLayout.timeSteps
        let vocabSize = preLayout.vocabSize

        var logProbs: [[Float]] = Array(repeating: [], count: timeSteps)
        var frameLogits = [Float](repeating: 0, count: vocabSize)

        for t in 0..<timeSteps {
            let frameOffset = t * vocabSize
            frameLogits.withUnsafeMutableBufferPointer { dst in
                flatLogits.withUnsafeBufferPointer { src in
                    guard let dstBase = dst.baseAddress, let srcBase = src.baseAddress else { return }
                    dstBase.update(from: srcBase + frameOffset, count: vocabSize)
                }
            }

            var row = logSoftmax(frameLogits, temperature: temperature)
            if blankBias != 0.0 && blankId >= 0 && blankId < row.count {
                row[blankId] -= blankBias
            }
            logProbs[t] = row
        }

        return logProbs
    }

    private static func readLogits(from ctcOutput: MLMultiArray, shape: [Int]) throws -> [Float] {
        try ctcOutput.withUnsafeBytes { rawBuffer in
            let layout = try validateOutputLayout(
                shape: shape,
                strides: ctcOutput.strides.map(\.intValue),
                dataType: ctcOutput.dataType
            )
            let timeSteps = layout.timeSteps
            let vocabSize = layout.vocabSize
            let totalCount = timeSteps * vocabSize
            var flatLogits = [Float](repeating: 0, count: totalCount)

            guard totalCount > 0 else {
                return flatLogits
            }
            guard rawBuffer.count >= layout.requiredBytes, let baseAddress = rawBuffer.baseAddress else {
                throw ASRError.processingFailed(
                    "CTC output buffer is too small (\(rawBuffer.count) < \(layout.requiredBytes) bytes)")
            }

            switch layout.dataType {
            case .float32:
                let source = baseAddress.bindMemory(
                    to: Float.self, capacity: layout.requiredBytes / MemoryLayout<Float>.stride)
                flatLogits.withUnsafeMutableBufferPointer { dst in
                    guard let dstBase = dst.baseAddress else { return }
                    if layout.vocabStride == 1 {
                        for t in 0..<timeSteps {
                            (dstBase + t * vocabSize).update(
                                from: source + t * layout.timeStride,
                                count: vocabSize
                            )
                        }
                    } else if layout.timeStride == 1 {
                        for v in 0..<vocabSize {
                            let vocabRow = source + v * layout.vocabStride
                            for t in 0..<timeSteps {
                                dstBase[t * vocabSize + v] = vocabRow[t]
                            }
                        }
                    } else {
                        for t in 0..<timeSteps {
                            let timeBase = t * layout.timeStride
                            let dstRow = dstBase + t * vocabSize
                            for v in 0..<vocabSize {
                                dstRow[v] = source[timeBase + v * layout.vocabStride]
                            }
                        }
                    }
                }
            case .float16:
                let source = baseAddress.bindMemory(
                    to: UInt16.self, capacity: layout.requiredBytes / MemoryLayout<UInt16>.stride)
                try flatLogits.withUnsafeMutableBufferPointer { dst in
                    guard let dstBase = dst.baseAddress else { return }
                    if layout.vocabStride == 1 {
                        for t in 0..<timeSteps {
                            try convertFloat16Row(
                                source: source + t * layout.timeStride,
                                destination: dstBase + t * vocabSize,
                                count: vocabSize
                            )
                        }
                    } else if layout.timeStride == 1 {
                        var rowBuffer = [Float](repeating: 0, count: timeSteps)
                        try rowBuffer.withUnsafeMutableBufferPointer { row in
                            guard let rowBase = row.baseAddress else { return }
                            for v in 0..<vocabSize {
                                try convertFloat16Row(
                                    source: source + v * layout.vocabStride,
                                    destination: rowBase,
                                    count: timeSteps
                                )
                                for t in 0..<timeSteps {
                                    dstBase[t * vocabSize + v] = rowBase[t]
                                }
                            }
                        }
                    } else {
                        for t in 0..<timeSteps {
                            let timeBase = t * layout.timeStride
                            let dstRow = dstBase + t * vocabSize
                            for v in 0..<vocabSize {
                                dstRow[v] = try convertFloat16Scalar(source[timeBase + v * layout.vocabStride])
                            }
                        }
                    }
                }
            default:
                throw ASRError.processingFailed("Unsupported CTC output data type: \(layout.dataType.rawValue)")
            }

            return flatLogits
        }
    }

    private static func convertFloat16Row(
        source: UnsafePointer<UInt16>,
        destination: UnsafeMutablePointer<Float>,
        count: Int
    ) throws {
        var sourceBuffer = vImage_Buffer(
            data: UnsafeMutableRawPointer(mutating: source),
            height: 1,
            width: vImagePixelCount(count),
            rowBytes: count * MemoryLayout<UInt16>.stride
        )
        var destBuffer = vImage_Buffer(
            data: UnsafeMutableRawPointer(destination),
            height: 1,
            width: vImagePixelCount(count),
            rowBytes: count * MemoryLayout<Float>.stride
        )
        let error = vImageConvert_Planar16FtoPlanarF(&sourceBuffer, &destBuffer, 0)
        guard error == kvImageNoError else {
            throw ASRError.processingFailed(
                "Failed to convert CTC output logits from Float16 (vImage error \(error))")
        }
    }

    private static func convertFloat16Scalar(_ bits: UInt16) throws -> Float {
        #if arch(arm64)
        return Float(Float16(bitPattern: bits))
        #else
        var value = bits
        var output: Float = 0
        try convertFloat16Row(source: &value, destination: &output, count: 1)
        return output
        #endif
    }

    private static func validateOutputLayout(
        shape: [Int],
        strides: [Int],
        dataType: MLMultiArrayDataType
    ) throws -> CtcOutputLayout {
        guard dataType == .float16 || dataType == .float32 else {
            throw ASRError.processingFailed("Unsupported CTC output data type: \(dataType.rawValue)")
        }
        guard shape.count == strides.count else {
            throw ASRError.processingFailed("CTC output shape/stride rank mismatch: \(shape) vs \(strides)")
        }
        guard shape.count == 3 || shape.count == 4 else {
            throw ASRError.processingFailed("Unexpected CTC output rank: \(shape)")
        }
        guard strides.allSatisfy({ $0 >= 0 }) else {
            throw ASRError.processingFailed("Negative CTC output stride: \(strides)")
        }

        let batchStride: Int
        let timeSteps: Int
        let vocabSize: Int
        let timeStride: Int
        let vocabStride: Int
        if shape.count == 3 {
            // Expected shape: [1, timeSteps, vocabSize]
            guard shape[0] == 1 else {
                throw ASRError.processingFailed("Unsupported CTC output batch shape: \(shape)")
            }
            batchStride = strides[0]
            timeSteps = shape[1]
            vocabSize = shape[2]
            timeStride = strides[1]
            vocabStride = strides[2]
        } else {
            // Expected shape: [1, vocabSize, 1, timeSteps]
            guard shape[0] == 1 && shape[2] == 1 else {
                throw ASRError.processingFailed("Unsupported CTC output shape: \(shape)")
            }
            batchStride = strides[0]
            vocabSize = shape[1]
            timeSteps = shape[3]
            vocabStride = strides[1]
            timeStride = strides[3]
        }

        guard timeSteps >= 0 && vocabSize >= 0 else {
            throw ASRError.processingFailed("Negative CTC output dimension: \(shape)")
        }
        if timeSteps == 0 || vocabSize == 0 {
            return CtcOutputLayout(
                dataType: dataType,
                timeSteps: timeSteps,
                vocabSize: vocabSize,
                timeStride: timeStride,
                vocabStride: vocabStride,
                requiredBytes: 0
            )
        }

        if timeSteps > 1 && timeStride <= 0 {
            throw ASRError.processingFailed(
                "Invalid CTC output time stride \(timeStride) for shape \(shape) and strides \(strides)")
        }
        if vocabSize > 1 && vocabStride <= 0 {
            throw ASRError.processingFailed(
                "Invalid CTC output vocabulary stride \(vocabStride) for shape \(shape) and strides \(strides)")
        }
        if timeSteps > 1 && vocabSize > 1 {
            let timeSpan = timeSteps.multipliedReportingOverflow(by: timeStride)
            let vocabSpan = vocabSize.multipliedReportingOverflow(by: vocabStride)
            let nonOverlapping =
                (!vocabSpan.overflow && timeStride >= vocabSpan.partialValue)
                || (!timeSpan.overflow && vocabStride >= timeSpan.partialValue)
            guard nonOverlapping else {
                throw ASRError.processingFailed(
                    "Overlapping CTC output strides \(strides) for shape \(shape)")
            }
        }

        let maxTimeOffset = (timeSteps - 1).multipliedReportingOverflow(by: timeStride)
        let maxVocabOffset = (vocabSize - 1).multipliedReportingOverflow(by: vocabStride)
        guard !maxTimeOffset.overflow && !maxVocabOffset.overflow else {
            throw ASRError.processingFailed(
                "CTC output stride offset overflow for shape \(shape) and strides \(strides)")
        }
        let maxOffset = maxTimeOffset.partialValue.addingReportingOverflow(maxVocabOffset.partialValue)
        let requiredElements = maxOffset.partialValue.addingReportingOverflow(1)
        guard !maxOffset.overflow && !requiredElements.overflow else {
            throw ASRError.processingFailed(
                "CTC output element span overflow for shape \(shape) and strides \(strides)")
        }
        guard batchStride >= requiredElements.partialValue else {
            throw ASRError.processingFailed(
                "CTC output batch stride \(batchStride) is smaller than required span \(requiredElements.partialValue) for shape \(shape) and strides \(strides)"
            )
        }

        let elementBytes = dataType == .float16 ? MemoryLayout<UInt16>.stride : MemoryLayout<Float>.stride
        let requiredBytes = requiredElements.partialValue.multipliedReportingOverflow(by: elementBytes)
        guard !requiredBytes.overflow else {
            throw ASRError.processingFailed("CTC output byte span overflow for shape \(shape) and strides \(strides)")
        }

        return CtcOutputLayout(
            dataType: dataType,
            timeSteps: timeSteps,
            vocabSize: vocabSize,
            timeStride: timeStride,
            vocabStride: vocabStride,
            requiredBytes: requiredBytes.partialValue
        )
    }

    private static func logSoftmax(_ logits: [Float], temperature: Float = 1.0) -> [Float] {
        guard !logits.isEmpty else { return [] }

        // Apply temperature scaling: divide logits by temperature before softmax
        // Higher temperature = softer distribution (spreads probability mass)
        // Lower temperature = sharper distribution (more peaked)
        let scaledLogits = temperature != 1.0 ? logits.map { $0 / temperature } : logits

        let maxLogit = scaledLogits.max() ?? 0
        var sumExp: Float = 0

        for i in 0..<scaledLogits.count {
            sumExp += expf(scaledLogits[i] - maxLogit)
        }

        let logSumExp = logf(sumExp)
        var result: [Float] = Array(repeating: 0, count: scaledLogits.count)

        // log_softmax(x_i) = (x_i - max) - log(sum(exp(x_j - max)))
        for i in 0..<scaledLogits.count {
            result[i] = (scaledLogits[i] - maxLogit) - logSumExp
        }

        return result
    }

    private func trimLogProbs(_ logProbs: [[Float]], audioSampleCount: Int) -> [[Float]] {
        guard !logProbs.isEmpty else { return logProbs }

        let totalFrames = logProbs.count
        if audioSampleCount >= maxModelSamples {
            return logProbs
        }

        let samplesPerFrame = Double(maxModelSamples) / Double(totalFrames)
        let validFrames = Int(ceil(Double(audioSampleCount) / samplesPerFrame))
        let clampedFrames = max(1, min(validFrames, totalFrames))

        if debugMode {
            logger.debug("[DEBUG] Trimming CTC frames:")
            logger.debug(
                "[DEBUG]   totalFrames=\(totalFrames), sampleCount=\(audioSampleCount), maxModelSamples=\(maxModelSamples)"
            )
            logger.debug(
                "[DEBUG]   samplesPerFrame=\(String(format: "%.2f", samplesPerFrame)), validFrames=\(validFrames), clampedFrames=\(clampedFrames)"
            )
        }

        return Array(logProbs.prefix(clampedFrames))
    }
}
