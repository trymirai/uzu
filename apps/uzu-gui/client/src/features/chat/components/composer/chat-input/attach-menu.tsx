import { Image as ImageIcon } from "lucide-react";
import { FileTextIcon, PlusIcon } from "@/components/icons/app-icons";
import { Button } from "@/components/ui/button";
import { PopoverMenu } from "@/components/ui/popover/popover-menu";
import { Text } from "@/components/ui/typography";

export type AttachMenuProps = {
  onSelectFile: () => void;
  onSelectImage: () => void;
};

export function AttachMenu({ onSelectFile, onSelectImage }: AttachMenuProps) {
  return (
    <PopoverMenu
      side="top"
      align="start"
      sideOffsetPx={8}
      className="min-w-[260px]"
      itemClassName="gap-3 px-2.5 py-2"
      trigger={
        <Button
          size="xs"
          kind="ghost"
          iconOnly
          ariaLabel="Attach file"
          icon={<PlusIcon size={18} aria-hidden />}
          className="rounded-full bg-control-fill text-text-secondary hover:bg-control-fill-hover hover:text-text-primary"
        />
      }
      items={[
        {
          id: "upload",
          icon: <FileTextIcon size={18} className="text-text-muted shrink-0" aria-hidden />,
          label: (
            <span>
              <Text as="span" color="primary" className="block text-[13px] font-[500] leading-[1.3]">
                Upload a file
              </Text>
              <Text as="span" color="muted" className="mt-0.5 block text-[12px] leading-[1.35]">
                Supports TXT, MD, JSON, CSV, YAML
              </Text>
            </span>
          ),
          onClick: onSelectFile,
        },
        {
          id: "upload-image",
          icon: <ImageIcon size={18} className="text-text-muted shrink-0" aria-hidden />,
          label: (
            <span>
              <Text as="span" color="primary" className="block text-[13px] font-[500] leading-[1.3]">
                Upload an image
              </Text>
              <Text as="span" color="muted" className="mt-0.5 block text-[12px] leading-[1.35]">
                Supports PNG, JPEG, WebP and more
              </Text>
            </span>
          ),
          onClick: onSelectImage,
        },
      ]}
    />
  );
}
