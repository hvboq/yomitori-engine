package li.joye.yakuyomi.engine

import java.util.concurrent.atomic.AtomicBoolean

/**
 * Drains logical calls before releasing instance-owned transport resources. This has no worker,
 * timer or queue. Close prevents new leases; an existing lease covers every retry and postprocess.
 * [transportIsIdle] must conservatively account for callbacks still finishing after cancellation.
 */
internal class OwnedCallLifetime(
    private val transportIsIdle: () -> Boolean,
    private val releaseResources: () -> Unit,
) : AutoCloseable {
    private val monitor = Any()
    private var closing = false
    private var active = 0
    private var released = false

    val isClosed: Boolean get() = synchronized(monitor) { closing }

    fun begin(): AutoCloseable? = synchronized(monitor) {
        if (closing) return@synchronized null
        check(active < Int.MAX_VALUE) { "Too many active translation calls" }
        active++
        Lease(this)
    }

    override fun close() {
        synchronized(monitor) { closing = true }
        releaseIfReady()
    }

    fun transportBecameIdle() = releaseIfReady()

    private fun finish() {
        synchronized(monitor) {
            check(active > 0) { "A translation lease was not active" }
            active--
        }
        releaseIfReady()
    }

    private fun releaseIfReady() {
        val candidate = synchronized(monitor) { closing && active == 0 && !released }
        if (!candidate || !runCatching { transportIsIdle() }.getOrDefault(false)) return
        // Closing already forbids new leases, so an eligible active count cannot increase.
        val releaseNow = synchronized(monitor) {
            if (!closing || active != 0 || released) false else {
                released = true
                true
            }
        }
        // External cleanup is outside the monitor and cannot replace a call's original outcome.
        if (releaseNow) runCatching { releaseResources() }
    }

    private class Lease(private val owner: OwnedCallLifetime) : AutoCloseable {
        private val finished = AtomicBoolean()

        override fun close() {
            if (finished.compareAndSet(false, true)) owner.finish()
        }
    }
}
