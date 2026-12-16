# KDE Wayland permission model

The application never bypasses KDE capture or input policy. Screen capture calls
only the user-session `org.freedesktop.portal.ScreenCast` flow: CreateSession,
SelectSources for exactly one window or monitor, Start, and OpenPipeWireRemote.
KDE owns the consent dialog. The returned PipeWire FD is ephemeral. Because the
portal's optional `size` property is compositor-coordinate metadata, a fixed,
bounded local GStreamer caps probe first discovers the actual video dimensions.
The reader validates the configured crop against those dimensions before starting
its fixed `shell=False` pipeline. A leaky one-frame queue drops stale frames, and
`videocrop` removes non-game monitor pixels before the Python pipe whenever a
crop is configured.

The portal transport does not use full object XML introspection. It uses fixed,
typed low-level D-Bus messages. It subscribes before the call and matches the
`org.freedesktop.portal.Request.Response` signal against the request path and
unique sender in the method reply. This works around portal XML
members that some `dbus-next` versions reject before ScreenCast is reached.

Live input is separately requested through `org.freedesktop.portal.RemoteDesktop`:
CreateSession, SelectDevices with the keyboard bit only, Start, then
NotifyKeyboardKeysym for Space press/release. It is unavailable before permission,
arming, and explicit Start. Sessions close on denial, error, emergency, and exit.
The keyboard notification accepts a session and key state. The portal's
`parent_window` identifies the caller's consent-dialog parent. The ScreenCast
window selection scopes capture. Neither interface gives this application a
verified keyboard target, so the dashboard requires a fresh acknowledgement and
gives the user a countdown to focus Geometry Dash before Start or Resume.
[RemoteDesktop interface](https://flatpak.github.io/xdg-desktop-portal/docs/doc-org.freedesktop.portal.RemoteDesktop.html#org-freedesktop-portal-remotedesktop-notifykeyboardkeysym)
[Window identifiers](https://flatpak.github.io/xdg-desktop-portal/docs/window-identifiers.html)

No service name, object path, interface, method, command, or key symbol comes from
configuration. No restore token is persisted. If the user bus, portal interface,
GStreamer PipeWire plugin, or KDE implementation is unavailable, the app reports
that capability as blocked while synthetic/Observe features remain usable. Do
not install host packages or weaken compositor policy on Bazzite.
