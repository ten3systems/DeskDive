"""Just enough window-manager bookkeeping for a private test display: the client list and focus."""
import time

from Xlib import X, Xatom, display

d = display.Display()
r, A = d.screen().root, d.intern_atom
r.change_property(A("_NET_SUPPORTED"), Xatom.ATOM, 32, [A("_NET_ACTIVE_WINDOW"), A("_NET_CLIENT_LIST")])
r.change_property(A("_NET_SUPPORTING_WM_CHECK"), Xatom.WINDOW, 32, [r.id])
r.change_attributes(event_mask=X.SubstructureNotifyMask)
while True:
    while d.pending_events():
        e = d.next_event()
        if e.type == X.ClientMessage and e.client_type == A("_NET_ACTIVE_WINDOW"):
            e.window.configure(stack_mode=X.Above)
            e.window.set_input_focus(X.RevertToParent, 0)
            r.change_property(A("_NET_ACTIVE_WINDOW"), Xatom.WINDOW, 32, [e.window.id])
    windows = []
    for w in r.query_tree().children:
        try:
            a = w.get_attributes()
            if a.map_state == X.IsViewable and not a.override_redirect and (w.get_wm_name() or w.get_wm_class()):
                windows.append(w.id)
        except Exception:
            pass
    for n in ("_NET_CLIENT_LIST", "_NET_CLIENT_LIST_STACKING"):
        r.change_property(A(n), Xatom.WINDOW, 32, windows)
    d.sync()
    time.sleep(0.1)
