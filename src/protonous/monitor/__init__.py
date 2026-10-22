"""The protonous monitor: watching trace databases from outside the instances that
write them.

It is a consumer of the framework, not part of it. It reads databases read-only, and
uses the core only through its public API. The core never imports it, so an
instance installs `protonous` alone, and a monitoring environment adds
`protonous[cli]`.
"""
