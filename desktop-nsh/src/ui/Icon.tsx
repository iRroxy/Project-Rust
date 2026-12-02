import { Image, token } from "nsh";

const outlines = {
  workspace: "M12 2.5 21 7.5v9l-9 5-9-5v-9l9-5ZM3 7.5l9 5 9-5m-9 5v9M7.5 5l9 5",
  chat: "M5 4h14a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H9l-5 4v-4a2 2 0 0 1-1-2V6a2 2 0 0 1 2-2Zm2 5h10M7 13h6",
  documents: "M4 6h5l2 2h9a1 1 0 0 1 1 1v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V7a1 1 0 0 1 1-1Z",
  quota: "M3 7h18v12H3zM3 10h18m-14 5h4M6 4h12",
  account: "M4 21v-2a4 4 0 0 1 4-4h8a4 4 0 0 1 4 4v2M16 7a4 4 0 1 1-8 0 4 4 0 0 1 8 0Z",
  document: "M6 3h8l4 4v14H6zM14 3v5h4m-9 4h6m-6 4h6",
  refresh: "M20 7v5h-5M4 17v-5h5m-4.4-3A8 8 0 0 1 18 6l2 6m-16 0 2 6a8 8 0 0 0 13.4-3",
  sun: "M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5M16 12a4 4 0 1 1-8 0 4 4 0 0 1 8 0Z",
  moon: "M20.9 13.6A9 9 0 0 1 10.4 3.1a9 9 0 1 0 10.5 10.5Z",
  plus: "M12 5v14M5 12h14",
  send: "M3 4l18 8-18 8 3-8-3-8Zm3 8h15",
  chevron: "m6 9 6 6 6-6",
  spark: "M12 2l2.6 7.4L22 12l-7.4 2.6L12 22l-2.6-7.4L2 12l7.4-2.6L12 2Z",
} as const;

const iconSources = Object.fromEntries(Object.entries(outlines).map(([name, path]) => [
  name,
  "data:image/svg+xml," + encodeURIComponent(
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="${path}" fill="none" stroke="#000" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"/></svg>`,
  ),
]));

export type IconName = keyof typeof outlines;

export function Icon(props: {
  name: IconName;
  tone?: "foreground" | "muted-foreground" | "accent-foreground" | "primary-foreground";
  size?: 16 | 18 | 20;
}) {
  return (
    <Image
      src={iconSources[props.name]}
      accessible={false}
      style={{ width: props.size ?? 16, height: props.size ?? 16, tintColor: token(props.tone ?? "muted-foreground") }}
    />
  );
}
