import CoreML
import Foundation
import XCTest

@testable import FluidAudio

final class CtcKeywordSpotterLayoutTests: XCTestCase {

    // MARK: - Input Buffer Writing & Zero-Padding

    func testWriteAudioSamplesCoversRanksTypesBoundariesAndReusedPoisonedBuffers() throws {
        let capacities = [240_000]
        let sampleLengths = [0, 1, 127, 16_000, 239_999, 240_000]

        for dataType in [MLMultiArrayDataType.float16, .float32] {
            for rank in [1, 2] {
                for capacity in capacities {
                    let shape: [NSNumber] =
                        rank == 1
                        ? [NSNumber(value: capacity)]
                        : [1, NSNumber(value: capacity)]
                    let strides: [NSNumber] =
                        rank == 1
                        ? [1]
                        : [NSNumber(value: capacity), 1]

                    // Consecutive writes into the same reused buffer (longest -> shortest -> boundary)
                    // with NaN/non-zero poisoning before every write.
                    var backing = Data(count: capacity * elementByteSize(for: dataType))
                    try backing.withUnsafeMutableBytes { rawBuffer in
                        guard let baseAddress = rawBuffer.baseAddress else {
                            XCTFail("Missing backing buffer base address")
                            return
                        }
                        let array = try MLMultiArray(
                            dataPointer: baseAddress,
                            shape: shape,
                            dataType: dataType,
                            strides: strides
                        )

                        for length in sampleLengths.reversed() {
                            poison(baseAddress, count: capacity, dataType: dataType)
                            let samples = makeSamples(count: length)
                            try CtcKeywordSpotter.writeAudioSamples(
                                samples,
                                into: array,
                                validSampleCount: length
                            )
                            assertAudioBufferMatches(
                                baseAddress,
                                expected: samples,
                                validCount: length,
                                capacity: capacity,
                                dataType: dataType,
                                context: "type=\(dataType.rawValue) rank=\(rank) len=\(length)"
                            )
                        }

                        // 240,001 samples clamped to 240,000 must succeed and match prefix bit-exactly.
                        poison(baseAddress, count: capacity, dataType: dataType)
                        let overLengthSamples = makeSamples(count: 240_001)
                        try CtcKeywordSpotter.writeAudioSamples(
                            overLengthSamples,
                            into: array,
                            validSampleCount: 240_000
                        )
                        assertAudioBufferMatches(
                            baseAddress,
                            expected: overLengthSamples,
                            validCount: 240_000,
                            capacity: capacity,
                            dataType: dataType,
                            context: "type=\(dataType.rawValue) rank=\(rank) len=240001-clamped"
                        )

                        // Multiple overlapping chunks matching computeLogProbsChunked (2s overlap = 32,000).
                        let fullAudio = makeSamples(count: 500_000)
                        let chunkSize = 240_000
                        let overlap = 32_000
                        let step = chunkSize - overlap
                        var start = 0
                        var chunkIndex = 0
                        while start < fullAudio.count {
                            let end = min(start + chunkSize, fullAudio.count)
                            let chunk = Array(fullAudio[start..<end])
                            poison(baseAddress, count: capacity, dataType: dataType)
                            try CtcKeywordSpotter.writeAudioSamples(
                                chunk,
                                into: array,
                                validSampleCount: chunk.count
                            )
                            assertAudioBufferMatches(
                                baseAddress,
                                expected: chunk,
                                validCount: chunk.count,
                                capacity: capacity,
                                dataType: dataType,
                                context: "type=\(dataType.rawValue) rank=\(rank) chunk=\(chunkIndex)"
                            )
                            if end >= fullAudio.count { break }
                            start += step
                            chunkIndex += 1
                        }
                        XCTAssertEqual(chunkIndex, 2)
                    }
                }
            }
        }
    }

    func testWriteAudioSamplesRejectsInvalidLayoutsWithoutTouchingPayload() throws {
        // Unsupported data types
        for badType in [MLMultiArrayDataType.int32, .double] {
            let array = try MLMultiArray(shape: [16], dataType: badType)
            assertProcessingFailed {
                try CtcKeywordSpotter.writeAudioSamples(
                    [Float](repeating: 1, count: 4), into: array, validSampleCount: 4)
            }
        }

        // Unsupported rank (3)
        let rank3 = try MLMultiArray(shape: [1, 1, 16], dataType: .float32)
        assertProcessingFailed {
            try CtcKeywordSpotter.writeAudioSamples([Float](repeating: 1, count: 4), into: rank3, validSampleCount: 4)
        }

        // Unsupported batch dimension (2)
        let badBatch = try MLMultiArray(shape: [2, 16], dataType: .float32)
        assertProcessingFailed {
            try CtcKeywordSpotter.writeAudioSamples(
                [Float](repeating: 1, count: 4), into: badBatch, validSampleCount: 4)
        }

        // Non-unit sample stride, zero stride, negative stride, and undersized batch stride
        // must fail before touching the poisoned buffer.
        var storage = [Float](repeating: 123.5, count: 64)
        let expectedSentinel = storage
        try storage.withUnsafeMutableBufferPointer { buffer in
            let base = UnsafeMutableRawPointer(buffer.baseAddress!)
            let invalidCases: [([NSNumber], [NSNumber])] = [
                ([16], [2]),
                ([16], [0]),
                ([16], [-1]),
                ([1, 16], [32, 2]),
                ([1, 16], [8, 1]),
            ]
            for (shape, strides) in invalidCases {
                let array = try MLMultiArray(
                    dataPointer: base,
                    shape: shape,
                    dataType: .float32,
                    strides: strides
                )
                assertProcessingFailed {
                    try CtcKeywordSpotter.writeAudioSamples(
                        [Float](repeating: 0.25, count: 4),
                        into: array,
                        validSampleCount: 4
                    )
                }
            }
        }
        XCTAssertEqual(storage, expectedSentinel)

        // Invalid validSampleCount values (negative, > source, > capacity / 240,001 into 240,000)
        let input = try MLMultiArray(shape: [240_000], dataType: .float16)
        assertProcessingFailed {
            try CtcKeywordSpotter.writeAudioSamples(
                [Float](repeating: 0.1, count: 4), into: input, validSampleCount: -1)
        }
        assertProcessingFailed {
            try CtcKeywordSpotter.writeAudioSamples([Float](repeating: 0.1, count: 4), into: input, validSampleCount: 5)
        }
        assertProcessingFailed {
            try CtcKeywordSpotter.writeAudioSamples(
                [Float](repeating: 0.1, count: 240_001),
                into: input,
                validSampleCount: 240_001
            )
        }
    }

    // MARK: - Output Reading & Layout Validation

    func testMakeLogProbsMatchesLegacyReaderBitExactlyAcrossRanksTypesAndStridedLayouts() throws {
        struct OutputCase {
            let label: String
            let shape: [Int]
            let strides: [Int]
            let timeSteps: Int
            let vocabSize: Int
            let timeStride: Int
            let vocabStride: Int
            let totalSlots: Int
        }

        let cases: [OutputCase] = [
            OutputCase(
                label: "rank3-contiguous",
                shape: [1, 13, 17],
                strides: [13 * 17, 17, 1],
                timeSteps: 13,
                vocabSize: 17,
                timeStride: 17,
                vocabStride: 1,
                totalSlots: 13 * 17
            ),
            OutputCase(
                label: "rank3-padded-rows",
                shape: [1, 13, 17],
                strides: [13 * 24, 24, 1],
                timeSteps: 13,
                vocabSize: 17,
                timeStride: 24,
                vocabStride: 1,
                totalSlots: 13 * 24
            ),
            OutputCase(
                label: "rank3-both-strided",
                shape: [1, 7, 9],
                strides: [9 * 16, 2, 16],
                timeSteps: 7,
                vocabSize: 9,
                timeStride: 2,
                vocabStride: 16,
                totalSlots: 9 * 16
            ),
            OutputCase(
                label: "rank4-contiguous",
                shape: [1, 17, 1, 13],
                strides: [17 * 13, 13, 13, 1],
                timeSteps: 13,
                vocabSize: 17,
                timeStride: 1,
                vocabStride: 13,
                totalSlots: 17 * 13
            ),
            OutputCase(
                label: "rank4-coreml-padded-rows",
                shape: [1, 1025, 1, 188],
                strides: [196_800, 192, 192, 1],
                timeSteps: 188,
                vocabSize: 1025,
                timeStride: 1,
                vocabStride: 192,
                totalSlots: 196_800
            ),
            OutputCase(
                label: "rank4-both-strided",
                shape: [1, 9, 1, 7],
                strides: [9 * 18, 18, 18, 2],
                timeSteps: 7,
                vocabSize: 9,
                timeStride: 2,
                vocabStride: 18,
                totalSlots: 9 * 18
            ),
        ]

        for dataType in [MLMultiArrayDataType.float16, .float32] {
            for testCase in cases {
                let blankId = testCase.vocabSize - 1
                var backing = Data(count: testCase.totalSlots * elementByteSize(for: dataType))
                try backing.withUnsafeMutableBytes { rawBuffer in
                    guard let baseAddress = rawBuffer.baseAddress else {
                        XCTFail("Missing backing buffer base address")
                        return
                    }
                    // Fill padding gaps with NaN so any wrong stride immediately fails comparison.
                    poison(baseAddress, count: testCase.totalSlots, dataType: dataType)

                    for t in 0..<testCase.timeSteps {
                        for v in 0..<testCase.vocabSize {
                            let offset = t * testCase.timeStride + v * testCase.vocabStride
                            let value = makeLogit(time: t, vocab: v)
                            writeScalar(value, into: baseAddress, at: offset, dataType: dataType)
                        }
                    }

                    let array = try MLMultiArray(
                        dataPointer: baseAddress,
                        shape: testCase.shape.map { NSNumber(value: $0) },
                        dataType: dataType,
                        strides: testCase.strides.map { NSNumber(value: $0) }
                    )

                    let actual = try CtcKeywordSpotter.makeLogProbs(
                        from: array,
                        blankId: blankId,
                        temperature: ContextBiasingConstants.ctcTemperature,
                        blankBias: ContextBiasingConstants.blankBias
                    )
                    let expected = try legacyMakeLogProbs(
                        from: array,
                        blankId: blankId,
                        temperature: ContextBiasingConstants.ctcTemperature,
                        blankBias: ContextBiasingConstants.blankBias
                    )

                    XCTAssertEqual(actual.count, expected.count, "\(dataType) \(testCase.label)")
                    for t in 0..<expected.count {
                        XCTAssertEqual(
                            actual[t].map(\.bitPattern),
                            expected[t].map(\.bitPattern),
                            "\(dataType) \(testCase.label) frame=\(t)"
                        )
                    }
                }
            }
        }
    }

    func testMakeLogProbsReturnsEmptyForZeroSizedOutput() throws {
        let emptyRank3 = try MLMultiArray(shape: [1, 0, 8], dataType: .float16)
        XCTAssertTrue(try CtcKeywordSpotter.makeLogProbs(from: emptyRank3, blankId: 7).isEmpty)

        let emptyRank4 = try MLMultiArray(shape: [1, 8, 1, 0], dataType: .float32)
        XCTAssertTrue(try CtcKeywordSpotter.makeLogProbs(from: emptyRank4, blankId: 7).isEmpty)
    }

    func testMakeLogProbsRejectsInvalidLayouts() throws {
        for badType in [MLMultiArrayDataType.int32, .double] {
            let array = try MLMultiArray(shape: [1, 4, 5], dataType: badType)
            assertProcessingFailed {
                _ = try CtcKeywordSpotter.makeLogProbs(from: array, blankId: 4)
            }
        }

        let rank2 = try MLMultiArray(shape: [4, 5], dataType: .float32)
        assertProcessingFailed { _ = try CtcKeywordSpotter.makeLogProbs(from: rank2, blankId: 4) }

        let rank5 = try MLMultiArray(shape: [1, 1, 4, 1, 5], dataType: .float32)
        assertProcessingFailed { _ = try CtcKeywordSpotter.makeLogProbs(from: rank5, blankId: 4) }

        let badBatch3 = try MLMultiArray(shape: [2, 4, 5], dataType: .float32)
        assertProcessingFailed { _ = try CtcKeywordSpotter.makeLogProbs(from: badBatch3, blankId: 4) }

        let badSingleton4 = try MLMultiArray(shape: [1, 5, 2, 4], dataType: .float32)
        assertProcessingFailed { _ = try CtcKeywordSpotter.makeLogProbs(from: badSingleton4, blankId: 4) }

        var backing = [Float](repeating: .nan, count: 256)
        try backing.withUnsafeMutableBufferPointer { buffer in
            let base = UnsafeMutableRawPointer(buffer.baseAddress!)
            let invalidCases: [([NSNumber], [NSNumber])] = [
                ([1, 10, 1, 10], [100, -1, 1, 1]),
                ([1, 10, 1, 10], [100, 0, 0, 1]),
                ([1, 10, 1, 10], [100, 16, 16, 0]),
                ([1, 10, 1, 10], [100, 5, 5, 1]),
                ([1, 10, 1, 10], [50, 16, 16, 1]),
                ([1, 10, 8], [80, 4, 1]),
                ([1, 10, 8], [40, 16, 1]),
            ]
            for (shape, strides) in invalidCases {
                let array = try MLMultiArray(
                    dataPointer: base,
                    shape: shape,
                    dataType: .float32,
                    strides: strides
                )
                assertProcessingFailed {
                    _ = try CtcKeywordSpotter.makeLogProbs(from: array, blankId: 9)
                }
            }
        }
    }

    // MARK: - Helpers

    private func makeSamples(count: Int) -> [Float] {
        let edgeValues: [Float] = [
            -0.0, 0.0, 1.0 / 3.0, -1.0 / 7.0, 3.0e-5, -5.96e-8, 0.00097751617,
        ]
        return (0..<count).map { index in
            if index < edgeValues.count {
                return edgeValues[index]
            }
            return Float((index % 511) - 255) / 257.0
        }
    }

    private func makeLogit(time: Int, vocab: Int) -> Float {
        if time == 0 {
            switch vocab {
            case 0: return -0.0
            case 1: return 1.0 / 3.0
            case 2: return -1.0 / 7.0
            case 3: return 3.0e-5  // Float16 subnormal
            case 4: return 0.00097751617  // rounding tie case
            default: break
            }
        }
        return Float(((time * 31 + vocab * 17) % 97) - 48) * (1.0 / 3.0)
    }

    private func elementByteSize(for dataType: MLMultiArrayDataType) -> Int {
        dataType == .float16 ? MemoryLayout<UInt16>.stride : MemoryLayout<Float>.stride
    }

    private func poison(_ baseAddress: UnsafeMutableRawPointer, count: Int, dataType: MLMultiArrayDataType) {
        if dataType == .float16 {
            let ptr = baseAddress.bindMemory(to: UInt16.self, capacity: count)
            for i in 0..<count {
                ptr[i] = i.isMultiple(of: 2) ? 0x7E00 : 0xBC00  // NaN and -1.0
            }
        } else {
            let ptr = baseAddress.bindMemory(to: Float.self, capacity: count)
            for i in 0..<count {
                ptr[i] = i.isMultiple(of: 2) ? .nan : -0.75
            }
        }
    }

    private func writeScalar(
        _ value: Float,
        into baseAddress: UnsafeMutableRawPointer,
        at offset: Int,
        dataType: MLMultiArrayDataType
    ) {
        if dataType == .float16 {
            let ptr = baseAddress.bindMemory(to: UInt16.self, capacity: offset + 1)
            ptr[offset] = Float16(value).bitPattern
        } else {
            let ptr = baseAddress.bindMemory(to: Float.self, capacity: offset + 1)
            ptr[offset] = value
        }
    }

    private func assertAudioBufferMatches(
        _ baseAddress: UnsafeMutableRawPointer,
        expected: [Float],
        validCount: Int,
        capacity: Int,
        dataType: MLMultiArrayDataType,
        context: String
    ) {
        if dataType == .float16 {
            let ptr = baseAddress.bindMemory(to: UInt16.self, capacity: capacity)
            for i in 0..<validCount {
                let expectedBits = Float16(expected[i]).bitPattern
                if ptr[i] != expectedBits {
                    XCTFail("Float16 mismatch at \(i) (\(context)): got \(ptr[i]), expected \(expectedBits)")
                    return
                }
            }
            for i in validCount..<capacity {
                if ptr[i] != 0 {
                    XCTFail("Float16 tail not zero at \(i) (\(context)): got 0x\(String(ptr[i], radix: 16))")
                    return
                }
            }
        } else {
            let ptr = baseAddress.bindMemory(to: UInt32.self, capacity: capacity)
            for i in 0..<validCount {
                let expectedBits = expected[i].bitPattern
                if ptr[i] != expectedBits {
                    XCTFail("Float32 mismatch at \(i) (\(context)): got \(ptr[i]), expected \(expectedBits)")
                    return
                }
            }
            for i in validCount..<capacity {
                if ptr[i] != 0 {
                    XCTFail("Float32 tail not zero at \(i) (\(context)): got 0x\(String(ptr[i], radix: 16))")
                    return
                }
            }
        }
    }

    private func legacyMakeLogProbs(
        from ctcOutput: MLMultiArray,
        blankId: Int,
        temperature: Float,
        blankBias: Float
    ) throws -> [[Float]] {
        let rank = ctcOutput.shape.count
        let timeSteps = rank == 3 ? ctcOutput.shape[1].intValue : ctcOutput.shape[3].intValue
        let vocabSize = rank == 3 ? ctcOutput.shape[2].intValue : ctcOutput.shape[1].intValue
        var logProbs = Array(repeating: Array(repeating: Float(0), count: vocabSize), count: timeSteps)
        for t in 0..<timeSteps {
            var logits = [Float](repeating: 0, count: vocabSize)
            for v in 0..<vocabSize {
                let idx: [NSNumber] =
                    rank == 3
                    ? [0, NSNumber(value: t), NSNumber(value: v)]
                    : [0, NSNumber(value: v), 0, NSNumber(value: t)]
                logits[v] = ctcOutput[idx].floatValue
            }
            let scaled = temperature != 1.0 ? logits.map { $0 / temperature } : logits
            let maxLogit = scaled.max() ?? 0
            var sumExp: Float = 0
            for v in scaled { sumExp += expf(v - maxLogit) }
            let logSumExp = logf(sumExp)
            var row = scaled.map { ($0 - maxLogit) - logSumExp }
            if blankBias != 0.0 && blankId < row.count {
                row[blankId] -= blankBias
            }
            logProbs[t] = row
        }
        return logProbs
    }

    private func assertProcessingFailed(
        file: StaticString = #filePath,
        line: UInt = #line,
        _ block: () throws -> Void
    ) {
        do {
            try block()
            XCTFail("Expected ASRError.processingFailed", file: file, line: line)
        } catch ASRError.processingFailed {
            // Expected.
        } catch {
            XCTFail("Expected ASRError.processingFailed, got \(error)", file: file, line: line)
        }
    }
}
