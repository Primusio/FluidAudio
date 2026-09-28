import Foundation
import XCTest

@testable import FluidAudio

final class VocabularyRescorerCanonicalPreservationTests: XCTestCase {
    func testPhrasePreservesCanonicalMatchesWholeWordsOnly() {
        XCTAssertTrue(
            VocabularyRescorer.phrasePreservesCanonical("customer assistant", normalizedCanonical: "customer assistant")
        )
        XCTAssertTrue(
            VocabularyRescorer.phrasePreservesCanonical(
                "customer assistant my", normalizedCanonical: "customer assistant"))
        XCTAssertTrue(
            VocabularyRescorer.phrasePreservesCanonical(
                "ja smart documentation", normalizedCanonical: "smart documentation"))
        XCTAssertTrue(VocabularyRescorer.phrasePreservesCanonical("openai", normalizedCanonical: "openai"))
        XCTAssertFalse(VocabularyRescorer.phrasePreservesCanonical("openai api", normalizedCanonical: "openai"))
        XCTAssertFalse(VocabularyRescorer.phrasePreservesCanonical("xopenai api", normalizedCanonical: "openai api"))
        XCTAssertFalse(VocabularyRescorer.phrasePreservesCanonical("openai apis", normalizedCanonical: "openai api"))
        XCTAssertFalse(
            VocabularyRescorer.phrasePreservesCanonical("custom assistant", normalizedCanonical: "customer assistant"))
    }

    func testCanonicalTermsPreserveNeighborsAndRepeatedOccurrences() async throws {
        let resources = try await loadLocalResources()
        let cases = [
            ("Customer Assistant My", "Customer Assistant"),
            ("Ja Smart Documentation", "Smart Documentation"),
            ("Patient Care Center da", "Patient Care Center"),
            ("CUSTOMER Assistant, My.", "Customer Assistant"),
            ("Customer Assistant My Customer Assistant My", "Customer Assistant"),
        ]

        for (source, canonical) in cases {
            let output = try await rescore(source, canonical: canonical, resources: resources)
            XCTAssertEqual(output.text, source, source)
            XCTAssertFalse(output.wasModified, source)
            XCTAssertTrue(output.replacements.isEmpty, source)
        }
    }

    func testCorrectionsStillApplyAcrossWordCountsAndPartialWordMatches() async throws {
        let resources = try await loadLocalResources()
        let cases = [
            ("Custom Assistant", "Customer Assistant"),
            ("Open AI API", "OpenAI API"),
            ("Patient Care Cen ter", "Patient Care Center"),
            ("OpenAI APIs", "OpenAI API"),
            ("XOpenAI API", "OpenAI API"),
        ]

        for (source, canonical) in cases {
            let output = try await rescore(source, canonical: canonical, resources: resources)
            XCTAssertEqual(output.text, canonical, source)
            XCTAssertTrue(output.wasModified, source)
            XCTAssertEqual(output.replacements.count, 1, source)
            XCTAssertEqual(output.replacements.first?.originalWord, source, source)
            XCTAssertEqual(output.replacements.first?.replacementWord, canonical, source)
        }
    }

    func testSingleWordCanonicalWithMultiWordAliasRetainsExistingBehavior() async throws {
        let resources = try await loadLocalResources()
        let source = "DocumentationAssistant a"
        let canonical = "DocumentationAssistant"
        let output = try await rescore(
            source,
            canonical: canonical,
            aliases: ["Documentation Assistant"],
            resources: resources
        )

        // This existing alias behavior is outside the canonical multi-word contract.
        XCTAssertEqual(output.text, canonical)
        XCTAssertTrue(output.wasModified)
        XCTAssertEqual(output.replacements.count, 1)
        XCTAssertEqual(output.replacements.first?.originalWord, source)
    }

    private func loadLocalResources() async throws -> (
        directory: URL, spotter: CtcKeywordSpotter, tokenizer: CtcTokenizer, vocabularySize: Int
    ) {
        let path = try XCTUnwrap(
            ProcessInfo.processInfo.environment["FLUID_AUDIO_CTC_MODEL_DIRECTORY"],
            "Set FLUID_AUDIO_CTC_MODEL_DIRECTORY to existing local CTC model and tokenizer files."
        )
        let directory = URL(fileURLWithPath: path, isDirectory: true)
        let models = try await CtcModels.loadDirect(from: directory)
        let tokenizer = try await CtcTokenizer.load(from: directory)
        return (
            directory, CtcKeywordSpotter(models: models, blankId: models.vocabulary.count),
            tokenizer, models.vocabulary.count + 1
        )
    }

    private func rescore(
        _ source: String,
        canonical: String,
        aliases: [String]? = nil,
        resources: (directory: URL, spotter: CtcKeywordSpotter, tokenizer: CtcTokenizer, vocabularySize: Int)
    ) async throws -> VocabularyRescorer.RescoreOutput {
        let tokens = resources.tokenizer.encode(canonical)
        XCTAssertFalse(tokens.isEmpty)
        let vocabulary = CustomVocabularyContext(terms: [
            CustomVocabularyTerm(text: canonical, aliases: aliases, ctcTokenIds: tokens)
        ])
        let rescorer = try await VocabularyRescorer.create(
            spotter: resources.spotter,
            vocabulary: vocabulary,
            ctcModelDirectory: resources.directory
        )
        let words = source.split(separator: " ")
        let timings = words.enumerated().map { index, word in
            TokenTiming(
                token: "▁" + word, tokenId: index,
                startTime: Double(index) * 0.2, endTime: Double(index + 1) * 0.2,
                confidence: 1
            )
        }
        // Uniform, normalized probabilities make the existing CTC boost decisive
        // for eligible matches. No model prediction or copied matching logic runs here.
        let logProbability = -log(Float(resources.vocabularySize))
        let logProbs = Array(
            repeating: Array(repeating: logProbability, count: resources.vocabularySize),
            count: words.count * 40 + 100
        )
        return rescorer.ctcTokenRescore(
            transcript: source,
            tokenTimings: timings,
            logProbs: logProbs,
            frameDuration: 0.01,
            cbw: 3,
            minSimilarity: 0.85
        )
    }
}
