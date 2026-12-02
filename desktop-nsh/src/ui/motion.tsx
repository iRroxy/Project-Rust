import { createMotion, effect, reduceMotion, View, type JSX, type ViewStyle } from "nsh";

export const motion = {
  feedback: 130,
  navigation: 180,
  replyStep: 220,
  ease: "ease-out",
  keyframeEase: "easeOut",
  pressScale: 0.97,
} as const;

export function transition(properties: string, duration: number = motion.feedback): ViewStyle {
  return {
    transitionProperty: properties,
    transitionDuration: reduceMotion() ? 0 : duration,
    transitionTimingFunction: motion.ease,
  };
}

export function FadeIn(props: { revision?: number | string; children: JSX.Element }) {
  const fade = createMotion();
  effect(() => {
    const revision = props.revision;
    void fade.play({
      keyframes: { opacity: [revision === undefined ? 0 : 0.7, 1] },
      duration: motion.navigation,
      easing: motion.keyframeEase,
    });
  });
  return <View class="min-h-0 flex-1" style={{ opacity: fade.opacity }}>{props.children}</View>;
}
