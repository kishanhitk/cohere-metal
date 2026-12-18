import Foundation
import Metal

extension Engine {
    /// The decoder of one chunk, for a token search that runs on the CPU. It holds the decoder cache of one text in
    /// the first slot of the beam search's state, so it is valid only inside the `transcribeStepped` search that gets it.
    public final class TokenStepper {
        /// The decoder's logits for the first token after the prompt.
        public let promptLogits: [Float]
        /// The most tokens after the prompt that the decoder cache holds, end token included.
        public let tokenLimit: Int
        /// The 16 kHz samples of the chunk.
        public let sampleCount: Int

        private unowned let engine: Engine
        private let beamState: BeamState
        private let promptCount: Int
        private let frames: Int
        private let isCancelled: () -> Bool
        /// The positions `0..<cached` hold the cache of the text so far.
        private var cached = 0

        fileprivate init(engine: Engine, beamState: BeamState, promptLogits: [Float], promptCount: Int, frames: Int,
                         sampleCount: Int, isCancelled: @escaping () -> Bool) {
            self.engine = engine
            self.beamState = beamState
            self.promptLogits = promptLogits
            self.promptCount = promptCount
            self.frames = frames
            self.sampleCount = sampleCount
            self.isCancelled = isCancelled
            tokenLimit = engine.maxLen - promptCount
        }

        /// Runs `token` through the decoder as token `position` after the prompt, on top of the cache of the tokens
        /// before it, and returns the logits for the next token. `position` is at most one past the last position
        /// run, and below `tokenLimit`. A position below the last one takes the text back to it: the decoder does
        /// not read the cache entries after the position again. Throws `CancellationError` when the search's
        /// `isCancelled` returns true.
        public func logits(after token: Int, at position: Int) throws -> [Float] {
            precondition((0 ... cached).contains(position) && position < tokenLimit,
                         "decoder position \(position) with \(cached) cached tokens and a limit of \(tokenLimit)")
            if isCancelled() { throw CancellationError() }
            let index = promptCount + position
            beamState.beamTokens[0].contents().assumingMemoryBound(to: Int32.self)[index] = Int32(token)
            engine.setDecodePosition(beamState.beamState[0], last: index)
            let commandBuffer = engine.gpu.queue.makeCommandBuffer()!
            let pass = Pass(commandBuffer, profiler: engine.profiler)
            engine.encodeOneBeamForward(pass, bs: beamState, kvSlot: 0, beamIdx: 0, S: frames, rows: 1)
            pass.end()
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            if let error = commandBuffer.error { throw error }
            cached = position + 1
            return engine.logits(of: beamState)
        }
    }

    public struct SteppedResult {
        public let text: String
        /// The tokens of every chunk's text, each end token included when the search reached it.
        public let tokens: Int
        /// Whether the search of every chunk reached the end token.
        public let reachedEnd: Bool
    }

    /// Transcribes `audio` with a token search that the caller runs on the CPU. The audio is split as
    /// `transcribeBeam` splits it, and a silent chunk has no text. For each other chunk, `search` gets the chunk's
    /// stepper and returns the tokens of its text without the end token, and whether it reached the end token.
    /// `isCancelled` is read before each chunk and each decoder step; when it returns true, the transcription stops
    /// and throws `CancellationError`.
    public func transcribeStepped(_ audio: [Float], mode: Mode = .clean, language: String = "en",
                                  isCancelled: @escaping () -> Bool = { false },
                                  search: (TokenStepper) throws -> (tokens: [Int], reachedEnd: Bool)) throws -> SteppedResult {
        guard let prompt = cfg.prompts[language]?[mode.rawValue] else { throw EngineError.badModel("unsupported lang \(language)") }
        try prepareBeamSearch()
        let bs = beamState!
        let limit = Int((cfg.mel.max_clip_s - cfg.mel.overlap_s) * 16000)
        let chunks = audio.count <= limit ? [audio[...]] : Engine.split(audio, config: cfg.mel)
        var texts: [String] = []
        var tokens = 0
        var reachedEnd = true
        for chunk in chunks {
            guard Engine.peakAmplitude(chunk) >= Engine.silencePeakThreshold else { continue }
            if isCancelled() { throw CancellationError() }
            let (T, T1, T2, T3) = frames(chunk.count)
            guard T >= 2 else { continue }

            chunk.withUnsafeBytes { _ = memcpy(audioBuf.contents(), $0.baseAddress!, $0.count) }
            let promptTokens = bs.beamTokens[0].contents().assumingMemoryBound(to: Int32.self)
            for (i, id) in prompt.enumerated() { promptTokens[i] = Int32(id) }
            setDecodePosition(bs.beamState[0], last: prompt.count - 1)
            let commandBuffer = gpu.queue.makeCommandBuffer()!
            let pass = Pass(commandBuffer, profiler: profiler)
            encodeMel(pass, samples: chunk.count, T: T, audio: audioBuf, mel: melBuf, stats: melStats)
            encodeEncoder(pass, T: T, T1: T1, T2: T2, T3: T3)
            encodeCrossKV(pass, from: enc, T3: T3)
            encodeOneBeamForward(pass, bs: bs, kvSlot: 0, beamIdx: 0, S: T3, rows: prompt.count)
            pass.end()
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            if let error = commandBuffer.error { throw error }

            let stepper = TokenStepper(engine: self, beamState: bs, promptLogits: logits(of: bs), promptCount: prompt.count,
                                       frames: T3, sampleCount: chunk.count, isCancelled: isCancelled)
            let found = try search(stepper)
            let text = detok.decode(found.tokens)
            if !text.isEmpty { texts.append(text) }
            tokens += found.tokens.count + (found.reachedEnd ? 1 : 0)
            reachedEnd = reachedEnd && found.reachedEnd
        }
        return SteppedResult(text: texts.joined(separator: Engine.separator(language)), tokens: tokens, reachedEnd: reachedEnd)
    }

    /// The decoder state of a beam whose last token is at `last`: the next forward pass reads `last + 1` cache entries.
    fileprivate func setDecodePosition(_ buffer: MTLBuffer, last: Int) {
        let state = buffer.contents().assumingMemoryBound(to: Int32.self)
        state[0] = Int32(last); state[1] = 0; state[2] = Int32(last + 1); state[3] = Int32(maxLen); state[4] = Int32(cfg.eos)
    }

    fileprivate func logits(of bs: BeamState) -> [Float] {
        Array(UnsafeBufferPointer(start: bs.beamLogits[0].contents().assumingMemoryBound(to: Float.self), count: cfg.decoder.vocab))
    }
}
