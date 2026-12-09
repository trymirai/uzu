import { readFile } from 'node:fs/promises';
import {
    ChatConfig,
    ChatContentBlockImage,
    ChatMessage,
    ChatReplyConfig,
    Engine,
    EngineConfig,
    ReasoningEffort
} from '@trymirai/uzu';

async function main() {
    let sources = [
        'https://assets.trymirai.com/images/artifacts/photo-cat.jpeg',
        'https://assets.trymirai.com/images/artifacts/photo-london.jpeg',
    ];

    let engineConfig = EngineConfig.create();
    let engine = await Engine.create(engineConfig);

    let model = await engine.model('trymirai/Qwen3.5-9B-M');
    if (!model) {
        throw new Error('Model not found');
    }
    for await (const update of await engine.download(model)) {
        process.stdout.write(`\rDownload progress: ${(update.progress * 100).toFixed(2)}%`);
    }
    console.log();

    let userMessage = ChatMessage.user();
    for (const source of sources) {
        userMessage = userMessage.withBlock(new ChatContentBlockImage(await loadImage(source)));
    }

    let session = await engine.chat(model, ChatConfig.create());
    let messages = [
        ChatMessage.system()
            .withText('You are a helpful assistant')
            .withReasoningEffort("Disabled" as ReasoningEffort),
        userMessage.withText("What's on the images?")
    ];
    let replies = await session.reply(messages, ChatReplyConfig.create().withTokenLimit(256));
    let message = replies[replies.length - 1]?.message;
    if (message) {
        console.log('Reasoning: ', message.reasoning ?? '');
        console.log('Text: ', message.text ?? '');
    }
}

async function loadImage(source: string): Promise<Uint8Array> {
    if (source.startsWith('http://') || source.startsWith('https://')) {
        let response = await fetch(source);
        if (!response.ok) {
            throw new Error(`${source}: ${response.status} ${response.statusText}`);
        }
        return new Uint8Array(await response.arrayBuffer());
    }
    return new Uint8Array(await readFile(source));
}

main().catch((error) => {
    console.error(error);
});
