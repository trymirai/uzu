import { expect, it } from "vitest";
import { Roles } from "@/types/chat";
import type { AttachedFile } from "@/types/files";
import type { Message } from "@/types/message";
import { attachmentStorage } from "./attachment-storage";
import { buildChatRunInput } from "./build-chat-run-input";

const file = (id: string, extension: string, content = ""): AttachedFile => ({
  id,
  name: `${id}.${extension}`,
  mimeType: "",
  size: 1,
  content,
  extension,
});

const photo = file("photo", "png");
const notes = file("notes", "md", "remember");
const history: Message[] = [
  { id: "u1", sender: Roles.User, text: "what is this?", timestamp: 1, attachmentIds: ["earlier"] },
  { id: "a1", sender: Roles.Assistant, text: "a cat", timestamp: 2 },
];

it("sends images by id and text files inside the prompt", () => {
  attachmentStorage.saveFile(file("earlier", "jpg"));
  const { messages } = buildChatRunInput({
    history,
    prompt: "and this?",
    attachments: [photo, notes],
    supportsVision: true,
  });

  expect(messages).toEqual([
    { role: Roles.User, content: "what is this?", imageIds: ["earlier"] },
    { role: Roles.Assistant, content: "a cat" },
    { role: Roles.User, content: "and this?\n\n```md\nremember\n```", imageIds: ["photo"] },
  ]);
});

it("leaves images out for a model that can't read them", () => {
  attachmentStorage.saveFile(file("earlier", "jpg"));
  const { messages } = buildChatRunInput({ history, prompt: "and this?", attachments: [photo], supportsVision: false });

  expect(messages.some((message) => "imageIds" in message)).toBe(false);
});
