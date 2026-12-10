import {
  getCurrentSystemPrompt,
  getCurrentTools,
  type AssistantMessage,
  type ImageContent,
  type JsonObject,
  type SimpleStreamOptions,
  type TranscriptContext,
} from "@earendil-works/pi-ai";
import {
  ChatContentBlockImage,
  ChatContentBlockToolCallResult,
  ChatMessage,
  ReasoningEffort,
  ToolCall,
  ToolDescriptionFunction,
  ToolFunction,
  ToolNamespace,
  Value,
  type ChatModelInfo,
} from "@trymirai/uzu";

export type InputBlock =
  | { type: "text"; text: string }
  | { type: "image"; data: string; mimeType: string }
  | { type: "thinking"; thinking: string }
  | { type: "toolCall"; id: string; name: string; arguments: JsonObject }
  | { type: "toolResult"; id: string; name: string; text: string };
export interface InputMessage {
  role: "system" | "user" | "assistant" | "tool";
  content: InputBlock[];
}
export interface Input {
  system: string;
  tools: { name: string; description: string; parameters: unknown }[];
  reasoning?: ReasoningEffort;
  messages: InputMessage[];
}

/**
 * Pi keeps every image a session produced in its history, even if the user later switches to a
 * text-only model, and expects text-only providers to substitute a placeholder rather than failing
 * the turn and stranding the session behind an unsendable message.
 */
function imagePlaceholder(image: ImageContent): string {
  return `[${image.mimeType} image omitted: this Uzu model reads text only]`;
}

export function assistantInput(message: AssistantMessage): InputMessage {
  return {
    role: "assistant",
    content: message.content.flatMap((block): InputBlock[] => {
      switch (block.type) {
        case "text":
          return [{ type: "text", text: block.text }];
        case "thinking":
          return block.redacted
            ? []
            : [{ type: "thinking", thinking: block.thinking }];
        case "toolCall":
          return [
            {
              type: "toolCall",
              id: block.id,
              name: block.name,
              arguments: block.arguments,
            },
          ];
      }
    }),
  };
}

export function prepareInput(
  context: TranscriptContext,
  info: ChatModelInfo,
  options: SimpleStreamOptions,
  supportsVision = false,
): Input {
  const tools =
    options.toolChoice === "none" ? [] : getCurrentTools(context.messages);
  if (tools.length && !info.capabilities.supportsTools)
    throw new Error("This Uzu model does not support tools");
  if (!tools.length && info.capabilities.requiresTools)
    throw new Error("This Uzu model requires tool declarations");
  const levels: Record<string, ReasoningEffort> = {
    minimal: ReasoningEffort.Low,
    low: ReasoningEffort.Low,
    medium: ReasoningEffort.Medium,
    high: ReasoningEffort.High,
    xhigh: ReasoningEffort.XHigh,
    max: ReasoningEffort.XHigh,
  };
  const requested = options.reasoning ? levels[options.reasoning] : undefined;
  const reasoning = !info.capabilities.supportsReasoning
    ? undefined
    : !requested && info.capabilities.supportsDisableReasoning
      ? ReasoningEffort.Disabled
      : requested && info.capabilities.reasoningEfforts.includes(requested)
        ? requested
        : (info.defaultReasoningEffort ?? ReasoningEffort.Default);
  const messages: InputMessage[] = [];
  const ignoredToolCalls = new Set<string>();
  for (const message of context.messages) {
    if (message.role === "system") continue;
    if (message.role === "assistant") {
      // Failed requests may contain incomplete tool calls that never ran.
      if (message.stopReason === "error" || message.stopReason === "aborted") {
        for (const block of message.content) {
          if (block.type === "toolCall") ignoredToolCalls.add(block.id);
        }
      } else messages.push(assistantInput(message));
    } else if (message.role === "user") {
      const content =
        typeof message.content === "string"
          ? [{ type: "text" as const, text: message.content }]
          : message.content;
      messages.push({
        role: "user",
        content: content.map(
          (block): InputBlock =>
            block.type === "image"
              ? supportsVision
                ? { type: "image", data: block.data, mimeType: block.mimeType }
                : { type: "text", text: imagePlaceholder(block) }
              : { type: "text", text: block.text },
        ),
      });
    } else {
      if (ignoredToolCalls.has(message.toolCallId)) continue;
      const hasImages =
        supportsVision &&
        message.content.some((block) => block.type === "image");
      if (!hasImages) {
        const text = message.content
          .map((block) =>
            block.type === "image" ? imagePlaceholder(block) : block.text,
          )
          .join("\n");
        messages.push({
          role: "tool",
          content: [
            {
              type: "toolResult",
              id: message.toolCallId,
              name: message.toolName,
              text,
            },
          ],
        });
      } else {
        // Keep one leading toolResult block for call-ID / tool-name attribution, followed by
        // images and any trailing text in their original order.
        const leadingText: string[] = [];
        let index = 0;
        while (index < message.content.length) {
          const block = message.content[index]!;
          if (block.type !== "text") break;
          leadingText.push(block.text);
          index++;
        }
        const blocks: InputBlock[] = [
          {
            type: "toolResult",
            id: message.toolCallId,
            name: message.toolName,
            text: leadingText.join("\n"),
          },
        ];
        for (; index < message.content.length; index++) {
          const block = message.content[index]!;
          if (block.type === "image") {
            blocks.push({
              type: "image",
              data: block.data,
              mimeType: block.mimeType,
            });
          } else {
            blocks.push({ type: "text", text: block.text });
          }
        }
        messages.push({ role: "tool", content: blocks });
      }
    }
  }
  return {
    system: getCurrentSystemPrompt(context.messages),
    tools,
    reasoning,
    messages,
  };
}

export function nativePreamble(input: Input): ChatMessage[] {
  let message = ChatMessage.system().withText(input.system);
  if (input.reasoning !== undefined)
    message = message.withReasoningEffort(input.reasoning);
  const messages = [message];
  if (input.tools.length)
    messages.push(
      ChatMessage.developer().withToolNamespaces(nativeTools(input)),
    );
  return messages;
}

export function nativeTools(input: Input): ToolNamespace[] {
  return [
    new ToolNamespace(
      "functions",
      undefined,
      input.tools.map(
        (tool) =>
          new ToolDescriptionFunction(
            new ToolFunction(
              tool.name,
              tool.description,
              new Value(JSON.stringify(tool.parameters)),
            ),
          ),
      ),
    ),
  ];
}

export function nativeMessage(message: InputMessage): ChatMessage {
  let native = ChatMessage[message.role]();
  for (const block of message.content) {
    switch (block.type) {
      case "text":
        native = native.withText(block.text);
        break;
      case "image":
        native = native.withBlock(
          new ChatContentBlockImage(Buffer.from(block.data, "base64")),
        );
        break;
      case "thinking":
        native = native.withReasoning(block.thinking);
        break;
      case "toolCall":
        native = native.withToolCall(
          new ToolCall(
            block.id,
            block.name,
            new Value(JSON.stringify(block.arguments)),
          ),
        );
        break;
      case "toolResult":
        native = native.withBlock(
          new ChatContentBlockToolCallResult(
            block.id,
            block.name,
            new Value(JSON.stringify(block.text)),
          ),
        );
        break;
    }
  }
  return native;
}
