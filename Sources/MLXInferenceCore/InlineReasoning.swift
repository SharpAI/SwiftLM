import MLXLMCommon

extension ModelContext {
    /// This context without a reasoning protocol, so generation keeps thinking text inline in `.chunk`.
    ///
    /// With a `reasoningConfig`, mlx-swift-lm sends a model's thinking as separate `.reasoning` events and
    /// removes the delimiters. SwiftLM reads only `.chunk` and splits `<think>…</think>` out of it itself,
    /// so a generation call that keeps the configuration silently loses the thinking text. Every
    /// SwiftLM generation call takes its context from here.
    public var withInlineReasoning: ModelContext {
        var context = self
        context.configuration.reasoningConfig = nil
        return context
    }
}
