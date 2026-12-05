import { useCallback, useState } from "react";
import type { Citation } from "../types/answer";

export function useSourceSelection(citations: Citation[], requestId: string) {
  const [selection, setSelection] = useState<{ resultKey: string; citationKey: string } | null>(null);
  const [sheet, setSheet] = useState<{ resultKey: string; open: boolean }>({ resultKey: "", open: false });
  const firstKey = citations[0]?.citation_key ?? null;
  const resultKey = requestId;
  const selectedKey = selection?.resultKey === resultKey ? selection.citationKey : firstKey;
  const sheetOpen = sheet.resultKey === resultKey && sheet.open;

  const selectSource = useCallback((citation: Citation) => {
    setSelection({ resultKey, citationKey: citation.citation_key });
    if (window.matchMedia("(max-width: 1199px)").matches) setSheet({ resultKey, open: true });
  }, [resultKey]);

  const setSheetOpen = useCallback((open: boolean) => {
    setSheet({ resultKey, open });
  }, [resultKey]);

  return { selectedKey, selectSource, sheetOpen, setSheetOpen };
}
