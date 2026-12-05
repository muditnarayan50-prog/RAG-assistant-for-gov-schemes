import { useRef } from "react";

/**
 * Radix restores focus to Dialog.Trigger automatically. Our dialogs are opened
 * from state, so capture the active control and restore it explicitly.
 */
export function useDialogFocusRestore() {
  const opener = useRef<HTMLElement | null>(null);

  return {
    onOpenAutoFocus: () => {
      opener.current = document.activeElement instanceof HTMLElement
        ? document.activeElement
        : null;
    },
    onCloseAutoFocus: (event: Event) => {
      event.preventDefault();
      opener.current?.focus();
    },
  };
}
