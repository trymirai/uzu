package com.trymirai.uzu.examples

import com.trymirai.uzu.Engine
import com.trymirai.uzu.EngineConfig
import com.trymirai.uzu.asFlow
import com.trymirai.uzu.create
import com.trymirai.uzu.shoji.ChatConfig
import com.trymirai.uzu.shoji.ChatContentBlock
import com.trymirai.uzu.shoji.ChatMessage
import com.trymirai.uzu.shoji.ChatReplyConfig
import com.trymirai.uzu.shoji.ReasoningEffort
import com.trymirai.uzu.system
import com.trymirai.uzu.user

suspend fun runVision() {
    val engine = Engine.create(EngineConfig.create())

    val model = checkNotNull(engine.model("trymirai/Qwen3.5-9B-M-Vision")) { "Model not found" }
    engine.download(model).asFlow().collect { update ->
        println("Download progress: %.2f%%".format(update.progress() * 100))
    }

    val session = engine.chat(model, ChatConfig.create())

    val messages = listOf(
        ChatMessage.system()
            .withText("You are a helpful assistant")
            .withReasoningEffort(ReasoningEffort.DISABLED),
        ChatMessage.user()
            .withBlock(ChatContentBlock.Image("https://assets.trymirai.com/images/artifacts/photo-cat.jpeg"))
            .withBlock(ChatContentBlock.Image("https://assets.trymirai.com/images/artifacts/photo-london.jpeg"))
            .withText("What's on the images?"),
    )

    val replyConfig = ChatReplyConfig.create().withTokenLimit(256u)
    val message = checkNotNull(session.reply(messages, replyConfig).lastOrNull()?.message) { "Reply is empty" }

    println("Reasoning: ${message.reasoning() ?: "empty"}")
    println("Text: ${message.text() ?: "empty"}")
}
