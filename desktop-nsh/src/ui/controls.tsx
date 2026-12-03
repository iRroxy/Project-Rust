import { reduceMotion, Text, View, type JSX, type ViewRef } from "nsh";
import { Button as BaseButton, Input as BaseInput, Select, Toggle, ToggleGroup, type SelectItem } from "nsh/base";
import { Icon, type IconName } from "./Icon";
import { motion, transition } from "./motion";

const focus = "focus-visible:border-ring";
const hover = "hover:bg-hover active:bg-pressed";

export function Button(props: {
  label: string;
  onPress: () => void;
  variant?: "primary" | "outline" | "ghost";
  size?: "compact" | "regular";
  icon?: IconName;
  iconOnly?: boolean;
  selected?: boolean;
  disabled?: boolean;
  busy?: boolean;
  testID?: string;
  ref?: (node: ViewRef) => void;
}) {
  const primary = () => props.variant === "primary";
  const variant = () => primary()
    ? "border-primary bg-primary hover:bg-primary-hover active:bg-primary-pressed"
    : `${props.variant === "outline" ? "border-input bg-card" : "border-transparent"} ${hover}`;
  return (
    <BaseButton
      ref={props.ref}
      testID={props.testID}
      accessibilityLabel={props.label}
      onPress={props.onPress}
      selected={props.selected}
      disabled={props.disabled}
      busy={props.busy}
      class={`shrink-0 flex-row items-center justify-center gap-2 rounded-(--radius) border disabled:opacity-50 selected:bg-accent ${focus} ${variant()} ${props.size === "compact" ? "h-8" : "h-10"} ${props.iconOnly ? "px-2" : "px-3"}`}
      style={transition("background-color, border-color, transform")}
      activeStyle={{ scale: reduceMotion() ? 1 : motion.pressScale }}
    >
      <If when={props.icon}>
        {(icon) => <Icon name={icon()} tone={primary() ? "primary-foreground" : "foreground"} />}
      </If>
      <If when={!props.iconOnly}>
        <Text class={`text-sm font-medium ${primary() ? "text-primary-foreground" : "text-foreground"}`}>{props.label}</Text>
      </If>
    </BaseButton>
  );
}

export function SidebarItem(props: { label: string; icon: IconName; selected: boolean; onPress: () => void; testID: string }) {
  return (
    <BaseButton
      testID={props.testID}
      accessibilityLabel={props.label}
      selected={props.selected}
      onPress={props.onPress}
      class={`h-11 flex-row items-center gap-3 rounded-(--radius) border border-transparent px-4 selected:bg-accent ${hover} ${focus}`}
      style={transition("background-color, border-color")}
    >
      <Icon name={props.icon} size={18} tone={props.selected ? "accent-foreground" : "muted-foreground"} />
      <Text class={props.selected ? "text-sm font-semibold text-accent-foreground" : "text-sm font-medium text-foreground"}>{props.label}</Text>
    </BaseButton>
  );
}

export function Card(props: { variant?: "plain" | "accent"; children: JSX.Element }) {
  return (
    <View class={`gap-3 rounded-(--radius-panel) border border-border p-4 ${props.variant === "accent" ? "bg-accent" : "bg-card"}`}>
      {props.children}
    </View>
  );
}

export function Badge(props: { label: string; tone?: "neutral" | "positive" | "caution" | "accent"; dot?: boolean }) {
  const colors = () => {
    switch (props.tone) {
      case "positive": return { surface: "bg-positive-surface", label: "text-positive", dot: "bg-positive" };
      case "caution": return { surface: "bg-caution-surface", label: "text-caution", dot: "bg-caution" };
      case "accent": return { surface: "bg-accent", label: "text-accent-foreground", dot: "bg-primary" };
      default: return { surface: "bg-muted", label: "text-muted-foreground", dot: "bg-muted-foreground" };
    }
  };
  return (
    <View class={`shrink-0 flex-row items-center gap-1.5 rounded-full px-2.5 py-1 ${colors().surface}`} style={transition("background-color", motion.navigation)}>
      <If when={props.dot}>
        <View class={`size-1.5 rounded-full ${colors().dot}`} />
      </If>
      <Text class={`text-xs font-medium ${colors().label}`}>{props.label}</Text>
    </View>
  );
}

export function Input(props: {
  label: string;
  placeholder: string;
  value: string;
  onChange: (value: string) => void;
  onSubmit?: () => void;
  maxLength?: number;
  masked?: boolean;
  multiline?: boolean;
  readonly?: boolean;
}) {
  return (
    <View class="min-w-0 flex-1 gap-1.5">
      <Text class="text-xs font-medium text-muted-foreground">{props.label}</Text>
      <BaseInput
        accessibilityLabel={props.label}
        placeholder={props.placeholder}
        value={props.value}
        onChange={({ value }) => props.onChange(value)}
        onSubmit={() => props.onSubmit?.()}
        submitBehavior={props.multiline ? "newline" : "submit"}
        masked={props.masked}
        multiline={props.multiline}
        readonly={props.readonly}
        maxLength={props.maxLength}
        class={`${props.multiline ? "h-24 py-2" : "h-10"} rounded-(--radius) border border-input bg-card px-3 text-sm text-foreground placeholder:text-muted-foreground ${focus}`}
        style={transition("border-color")}
      />
    </View>
  );
}

export function Filter(props: { label: string; items: SelectItem[]; value: string; onChange: (value: string) => void; disabled?: boolean }) {
  return (
    <View class="w-40 gap-1.5">
      <Text class="text-xs font-medium text-muted-foreground">{props.label}</Text>
      <Select
        accessibilityLabel={props.label}
        items={props.items}
        value={props.value}
        disabled={props.disabled}
        onChange={({ value }) => { if (value !== null) props.onChange(value); }}
        offset={4}
        cover={false}
        popupClass="rounded-(--radius) border border-border bg-card"
        popupStyle={transition("opacity, transform")}
        popupStartingClass="opacity-0 motion-reduce:opacity-100"
        popupEndingClass="opacity-0 motion-reduce:opacity-100"
        listClass="p-1"
        itemClass="rounded-(--radius) px-3 py-2 text-sm text-foreground focus:bg-hover selected:bg-accent"
        trigger={
          <View class={`h-10 flex-row items-center justify-between gap-2 rounded-(--radius) border border-input bg-card px-3 ${hover} ${focus}`} style={transition("background-color, border-color")}>
            <Text class="text-sm text-foreground">{props.items.find((item) => item.value === props.value)?.title}</Text>
            <Icon name="chevron" />
          </View>
        }
      />
    </View>
  );
}

export function Segmented<T extends string>(props: { options: readonly T[]; value: T; onChange: (value: T) => void }) {
  return (
    <ToggleGroup class="shrink-0 flex-row gap-1 rounded-(--radius) bg-muted p-1">
      <Each of={props.options}>
        {(option) => (
          <Toggle
            pressed={props.value === option()}
            accessibilityLabel={option()}
            onChange={() => props.onChange(option())}
            class={`h-7 items-center justify-center rounded-md border border-transparent px-3 aria-pressed:bg-card ${hover} ${focus}`}
            style={transition("background-color, border-color")}
          >
            <Text class={props.value === option() ? "text-xs font-semibold text-accent-foreground" : "text-xs font-medium text-muted-foreground"}>{option()}</Text>
          </Toggle>
        )}
      </Each>
    </ToggleGroup>
  );
}
