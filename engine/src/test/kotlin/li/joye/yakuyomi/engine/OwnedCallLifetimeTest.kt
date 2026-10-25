package li.joye.yakuyomi.engine

import android.graphics.Typeface
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import java.lang.reflect.Modifier
import java.util.concurrent.CancellationException
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

class OwnedCallLifetimeTest {
    @Test fun idleCloseReleasesOnceAndRejectsLaterCalls() {
        val released = AtomicInteger()
        val owner = OwnedCallLifetime({ true }) { released.incrementAndGet() }
        owner.close()
        owner.close()
        owner.transportBecameIdle()
        assertEquals(1, released.get())
        assertNull(owner.begin())
    }

    @Test fun closeDuringACallWaitsForThatLogicalCall() {
        val released = AtomicInteger()
        val owner = OwnedCallLifetime({ true }) { released.incrementAndGet() }
        val lease = checkNotNull(owner.begin())
        owner.close()
        assertNull(owner.begin())
        assertEquals(0, released.get())
        lease.close()
        assertEquals(1, released.get())
    }

    @Test fun everyAlreadyStartedCallMustFinishBeforeRelease() {
        val released = AtomicInteger()
        val owner = OwnedCallLifetime({ true }) { released.incrementAndGet() }
        val first = checkNotNull(owner.begin())
        val second = checkNotNull(owner.begin())
        owner.close()
        first.close()
        owner.transportBecameIdle()
        assertEquals(0, released.get())
        second.close()
        assertEquals(1, released.get())
    }

    @Test fun duplicateLeaseCloseCannotFinishAnotherCall() {
        val released = AtomicInteger()
        val owner = OwnedCallLifetime({ true }) { released.incrementAndGet() }
        val first = checkNotNull(owner.begin())
        val second = checkNotNull(owner.begin())
        owner.close()
        first.close()
        first.close()
        assertEquals(0, released.get())
        second.close()
        assertEquals(1, released.get())
    }

    @Test fun cancelledCallCallbacksCanFinishBeforeTransportIsReleased() {
        val idle = AtomicBoolean(false)
        val released = AtomicInteger()
        val owner = OwnedCallLifetime(idle::get) { released.incrementAndGet() }
        val lease = checkNotNull(owner.begin())
        owner.close()
        lease.close()
        assertEquals(0, released.get())
        idle.set(true)
        owner.transportBecameIdle()
        owner.transportBecameIdle()
        assertEquals(1, released.get())
    }

    @Test fun transportIdleBetweenRetriesDoesNotReleaseAnActiveLogicalCall() {
        val released = AtomicInteger()
        val owner = OwnedCallLifetime({ true }) { released.incrementAndGet() }
        val lease = checkNotNull(owner.begin())
        owner.close()
        repeat(3) { owner.transportBecameIdle() }
        assertEquals(0, released.get())
        lease.close()
        assertEquals(1, released.get())
    }

    @Test fun anIdleTransportDoesNotReleaseAnOwnerThatHasNotClosed() {
        val released = AtomicInteger()
        val owner = OwnedCallLifetime({ true }) { released.incrementAndGet() }
        checkNotNull(owner.begin()).close()
        repeat(3) { owner.transportBecameIdle() }
        assertEquals(0, released.get())
        val next = checkNotNull(owner.begin())
        assertNotNull(next)
        next.close()
        owner.close()
        assertEquals(1, released.get())
    }

    @Test fun cleanupFailureCannotReplaceAnOriginalCancellation() {
        val released = AtomicInteger()
        val owner = OwnedCallLifetime({ true }) {
            released.incrementAndGet()
            error("owned cleanup failed")
        }
        val lease = checkNotNull(owner.begin())
        val original = CancellationException("neutral cancellation")
        val actual = assertThrows(CancellationException::class.java) {
            owner.close()
            try {
                throw original
            } finally {
                lease.close()
            }
        }
        assertSame(original, actual)
        owner.close()
        assertEquals(1, released.get())
        assertNull(owner.begin())
    }

    @Test fun cleanupFailureCannotReplaceASuccessfulCallValue() {
        val owner = OwnedCallLifetime({ true }) { error("owned cleanup failed") }
        val lease = checkNotNull(owner.begin())
        val value = try {
            owner.close()
            "neutral result"
        } finally {
            lease.close()
        }
        assertEquals("neutral result", value)
        assertNull(owner.begin())
    }

    @Test fun transientIdleInspectionFailureCannotReplaceTheCallOutcome() {
        val inspectFails = AtomicBoolean(true)
        val released = AtomicInteger()
        val owner = OwnedCallLifetime({
            if (inspectFails.get()) error("inspection unavailable")
            true
        }) { released.incrementAndGet() }
        val lease = checkNotNull(owner.begin())
        owner.close()
        lease.close()
        assertEquals(0, released.get())
        inspectFails.set(false)
        owner.transportBecameIdle()
        assertEquals(1, released.get())
    }

    @Test fun concurrentLastCallsReleaseExactlyOnce() {
        val released = AtomicInteger()
        val owner = OwnedCallLifetime({ true }) { released.incrementAndGet() }
        val leases = List(8) { checkNotNull(owner.begin()) }
        val executor = Executors.newFixedThreadPool(leases.size)
        val ready = CountDownLatch(leases.size)
        val finish = CountDownLatch(1)
        try {
            val jobs = leases.map { lease ->
                executor.submit {
                    ready.countDown()
                    check(finish.await(5, TimeUnit.SECONDS))
                    lease.close()
                    owner.transportBecameIdle()
                    owner.close()
                }
            }
            assertTrue(ready.await(5, TimeUnit.SECONDS))
            owner.close()
            assertNull(owner.begin())
            assertEquals(0, released.get())
            finish.countDown()
            jobs.forEach { it.get(5, TimeUnit.SECONDS) }
            assertEquals(1, released.get())
        } finally {
            finish.countDown()
            executor.shutdownNow()
            assertTrue(executor.awaitTermination(5, TimeUnit.SECONDS))
        }
    }

    @Test fun cleanupRunsOutsideTheLifetimeMonitor() {
        val executor = Executors.newSingleThreadExecutor()
        val inspected = AtomicBoolean()
        lateinit var owner: OwnedCallLifetime
        owner = OwnedCallLifetime({ true }) {
            val newLease = executor.submit<AutoCloseable?> { owner.begin() }.get(5, TimeUnit.SECONDS)
            inspected.set(newLease == null)
        }
        try {
            owner.close()
            assertTrue(inspected.get())
        } finally {
            executor.shutdownNow()
            assertTrue(executor.awaitTermination(5, TimeUnit.SECONDS))
        }
    }

    @Test fun oldPublicConstructorsAndDefaultArgumentShapeRemainAvailable() {
        val arguments = arrayOf(
            Detector::class.java,
            OcrRecognizer::class.java,
            Translator::class.java,
            Inpainter::class.java,
            EngineConfig::class.java,
            Typeface::class.java,
        )
        assertTrue(Modifier.isPublic(Pipeline::class.java.getConstructor(*arguments).modifiers))
        val marker = Class.forName("kotlin.jvm.internal.DefaultConstructorMarker")
        assertTrue(Pipeline::class.java.getDeclaredConstructor(*arguments, Integer.TYPE, marker).isSynthetic)
        assertTrue(Modifier.isPublic(LlmTranslator::class.java.getConstructor(
            String::class.java,
            TranslatorConfig::class.java,
            Function1::class.java,
        ).modifiers))
    }
}
