# Project Rust Workbench

The workbench targets Windows Win32 and Direct2D at desktop density. The rail holds workspace navigation and quota. Each view has one primary workspace with its own scroll region. Light uses cool paper and white surfaces. Dark uses charcoal with the same teal accent. Semantic colors, corner radii and spacing are shared by the controls. Shell icons use a single 24-point outline grid with 16 and 18 point display sizes.

## Motion inventory

| Interaction | Motion |
| --- | --- |
| Buttons, sidebar and mode controls | 130 ms ease-out color and press transitions. Compact buttons compress to 0.97. Row labels stay in place. |
| Sidebar navigation | The active marker slides between rows over 180 ms. The incoming view fades in over 180 ms. |
| Theme and backend status | Surface colors and the status wash transition over 180 ms. Native File, View and Window menus use system motion. |
| Chat | The transcript scrolls to a new turn. A demo reply reveals numbered steps at 220 ms intervals. |
| Documents and ledger | Filtered rows, ledger page changes and new records use a short fade. The ledger keeps its rows while loading. Counts and quota show the committed values immediately. |
| Account and SaaS actions | The account view uses the shared navigation fade and segmented control. Busy, error, session and settlement states update in place. |

Reduced-motion settings remove transforms, fades and animated scrolling. Demo replies show all steps together with reduced motion.

The chat transcript uses a native scroll view with keyed messages. The v0.7.2 Win32 virtual list initially clipped variable-height message bubbles. Documents and ledger entries use virtualized lists.
