package li.joye.yakuyomi.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference
import kotlin.concurrent.thread

/** Wire validation and ownership only: this suite never loads Android or native model code. */
@OptIn(NcnnLoadDiagnosticApi::class)
class NcnnLoadDiagnosticTest {
    @Test
    fun loadSnapshotsRetainActualOptionsVersionsAndSamplingBracketsWithoutAliasingTheWireBuffer() {
        val raw = load()
        val report = NcnnLoadDiagnosticCodec.decodeLoad(raw, hasHandle = true)
        assertTrue(report.loaded)
        assertEquals(20261002, report.headerVersionNumber)
        assertEquals(20261003, report.linkedVersionNumber) // A mismatch is observed, not silently rewritten.
        assertEquals(0, report.paramResult)
        assertEquals(0, report.modelResult)
        assertFalse(report.usedExtendedOptions)
        assertFalse(report.winogradDisabled)
        assertEquals(5, report.snapshots.size)
        assertNull(report.snapshots.first().options)
        val sample = report.snapshots[2]
        assertEquals(NcnnLoadStage.AFTER_CONFIG, sample.stage)
        assertEquals(10L, sample.sampleOverheadNs)
        assertEquals(1000L, sample.allocatedBytes)
        assertEquals(2000L, sample.arenaBytes)
        assertEquals(3000L, sample.mappedBytes)
        assertEquals(4000L, sample.freeBytes)
        val options = requireNotNull(sample.options)
        assertEquals(2, options.numThreads)
        assertEquals(20, options.openmpBlocktime)
        assertTrue(options.lightmode)
        assertFalse(options.useWinogradConvolution)
        assertTrue(options.useWinograd23Convolution)
        assertFalse(options.useWinograd43Convolution)
        assertTrue(options.useWinograd63Convolution)
        assertFalse(options.useSgemmConvolution)
        assertTrue(options.usePackingLayout)
        assertFalse(options.useFp16Packed)
        assertTrue(options.useFp16Storage)
        assertFalse(options.useFp16Arithmetic)
        assertTrue(options.useBf16Storage)
        assertFalse(options.useBf16Packed)
        assertTrue(options.useInt8Inference)
        assertFalse(options.useInt8Packed)
        assertTrue(options.useInt8Storage)
        assertFalse(options.useInt8Arithmetic)
        assertTrue(options.useLocalPoolAllocator)
        assertFalse(options.useMappedModelLoading)
        assertTrue(options.useA53A55OptimizedKernel)
        assertFalse(options.useVulkanCompute)
        raw.fill(-1)
        assertEquals(2, requireNotNull(report.snapshots[2].options).numThreads)
        assertEquals(1000L, report.snapshots[2].allocatedBytes)
    }

    @Test
    fun failedLoadRequiresPostDeleteObservationAndNeverClaimsAnOpenHandle() {
        val raw = load(loaded = false)
        raw[3] = 0
        raw[4] = -100
        raw[7] = 1
        raw[8] = 1
        val report = NcnnLoadDiagnosticCodec.decodeLoad(raw, hasHandle = false)
        assertFalse(report.loaded)
        assertTrue(report.usedExtendedOptions)
        assertTrue(report.winogradDisabled)
        assertEquals(0, report.paramResult)
        assertEquals(-100, report.modelResult)
        assertEquals(
            listOf(
                NcnnLoadStage.BEFORE_NEW_NET,
                NcnnLoadStage.AFTER_NEW_NET,
                NcnnLoadStage.AFTER_CONFIG,
                NcnnLoadStage.AFTER_LOAD_PARAM,
                NcnnLoadStage.AFTER_LOAD_MODEL,
                NcnnLoadStage.AFTER_FAILED_DELETE,
            ),
            report.snapshots.map { it.stage },
        )
        assertNull(report.snapshots.last().options)
        rejects { NcnnLoadDiagnosticCodec.decodeLoad(raw, hasHandle = true) }
        rejects { NcnnLoadDiagnosticCodec.decodeLoad(load(), hasHandle = false) }
        val missingDelete = raw.copyOf().also { it[5] = 5 }
        rejects { NcnnLoadDiagnosticCodec.decodeLoad(missingDelete, hasHandle = false) }
    }

    @Test
    fun failedParamLoadSkipsLoadModelAndRequiresFiveStageDeletedReport() {
        val raw = load(loaded = false, paramFailed = true)
        raw[3] = -3
        raw[7] = 1
        val report = NcnnLoadDiagnosticCodec.decodeLoad(raw, hasHandle = false)
        assertFalse(report.loaded)
        assertTrue(report.usedExtendedOptions)
        assertFalse(report.winogradDisabled)
        assertEquals(-3, report.paramResult)
        assertEquals(NcnnLoadReport.MODEL_RESULT_SKIPPED, report.modelResult)
        assertEquals(
            listOf(
                NcnnLoadStage.BEFORE_NEW_NET,
                NcnnLoadStage.AFTER_NEW_NET,
                NcnnLoadStage.AFTER_CONFIG,
                NcnnLoadStage.AFTER_LOAD_PARAM,
                NcnnLoadStage.AFTER_FAILED_DELETE,
            ),
            report.snapshots.map { it.stage },
        )
        assertNull(report.snapshots.last().options)
        rejects { NcnnLoadDiagnosticCodec.decodeLoad(raw, hasHandle = true) }
        // A param failure must report MODEL_RESULT_SKIPPED and never include AFTER_LOAD_MODEL.
        rejects { NcnnLoadDiagnosticCodec.decodeLoad(raw.copyOf().also { it[4] = 0 }, hasHandle = false) }
        rejects { NcnnLoadDiagnosticCodec.decodeLoad(raw.copyOf().also { it[4] = -1 }, hasHandle = false) }
        rejects {
            NcnnLoadDiagnosticCodec.decodeLoad(
                load(loaded = false).also {
                    it[3] = -3
                    it[4] = NcnnLoadReport.MODEL_RESULT_SKIPPED.toLong()
                },
                hasHandle = false,
            )
        }
        val afterDelete = NcnnLoadDiagnosticCodec.LOAD_HEADER_LONGS + 4 * NcnnLoadDiagnosticCodec.SAMPLE_LONGS
        rejects { NcnnLoadDiagnosticCodec.decodeLoad(raw.copyOf().also { it[afterDelete + 8] = 1 }, hasHandle = false) }
        rejects { NcnnLoadDiagnosticCodec.decodeLoad(raw.copyOf().also { it[it.lastIndex] = 1 }, hasHandle = false) }
    }

    @Test
    fun invalidHeadersLengthsReservedFieldsAndTrailingDataAreRejected() {
        for (size in listOf(0, NcnnLoadDiagnosticCodec.LOAD_LONGS - 1, NcnnLoadDiagnosticCodec.LOAD_LONGS + 1)) {
            rejects { NcnnLoadDiagnosticCodec.decodeLoad(LongArray(size), hasHandle = true) }
        }
        val invalidHeaders = listOf(
            0 to 2L, 1 to 0L, 2 to Long.MAX_VALUE, 5 to 4L, 6 to 2L, 7 to -1L, 8 to 2L, 9 to 1L,
        )
        for ((index, value) in invalidHeaders) {
            rejects { NcnnLoadDiagnosticCodec.decodeLoad(load().also { it[index] = value }, hasHandle = true) }
        }
        rejects { NcnnLoadDiagnosticCodec.decodeLoad(load().also { it[it.lastIndex] = 1 }, hasHandle = true) }
        rejects { NcnnLoadDiagnosticCodec.decodeLoad(load().also { it[3] = -1 }, hasHandle = true) }
    }

    @Test
    fun stageClockAllocatorAndOptionsLifetimeCorruptionCannotBecomeAValidLoadReport() {
        val header = NcnnLoadDiagnosticCodec.LOAD_HEADER_LONGS
        val step = NcnnLoadDiagnosticCodec.SAMPLE_LONGS
        val corruptions = listOf(
            header to 2L,
            header + step to 1L,
            header + 1 to 0L,
            header + 2 to 99L,
            header + step + 1 to 109L,
            header + 3 to -1L,
            header + 7 to 1L,
            header + 8 to 1L,
            header + step + 7 to 0L,
            header + step + 10 to 2L,
        )
        for ((index, value) in corruptions) {
            rejects { NcnnLoadDiagnosticCodec.decodeLoad(load().also { it[index] = value }, hasHandle = true) }
        }
        val afterDelete = header + 5 * step
        rejects {
            NcnnLoadDiagnosticCodec.decodeLoad(
                load(loaded = false).also { it[afterDelete + 8] = 1 },
                hasHandle = false,
            )
        }
    }

    @Test
    fun readOnlyOptionsRejectInvalidBooleanThreadAndIntegerValues() {
        val raw = LongArray(NcnnLoadDiagnosticCodec.OPTIONS_LONGS)
        versions(raw)
        options(raw, NcnnLoadDiagnosticCodec.OPTIONS_HEADER_LONGS)
        assertEquals(2, NcnnLoadDiagnosticCodec.decodeOptions(raw).numThreads)
        val invalidOptions = listOf(
            0 to 0L, 0 to 4097L, 0 to Long.MAX_VALUE, 1 to -1L, 1 to Long.MAX_VALUE, 5 to 3L,
        )
        for ((offset, value) in invalidOptions) {
            rejects {
                NcnnLoadDiagnosticCodec.decodeOptions(
                    raw.copyOf().also { it[NcnnLoadDiagnosticCodec.OPTIONS_HEADER_LONGS + offset] = value },
                )
            }
        }
        rejects { NcnnLoadDiagnosticCodec.decodeOptions(raw.copyOf(raw.size - 1)) }
    }

    @Test
    fun releaseReportsRequireTheOptionsToEndWithTheNativeLifetime() {
        val report = NcnnLoadDiagnosticCodec.decodeRelease(releaseWire())
        assertEquals(listOf(NcnnLoadStage.BEFORE_DELETE, NcnnLoadStage.AFTER_DELETE), report.snapshots.map { it.stage })
        assertTrue(requireNotNull(report.snapshots.first().options).lightmode)
        assertNull(report.snapshots.last().options)
        for ((index, value) in listOf(0 to 0L, 3 to 1L, 4 to 1L, 5 to 8L, 42 to 1L)) {
            rejects { NcnnLoadDiagnosticCodec.decodeRelease(releaseWire().also { it[index] = value }) }
        }
        rejects {
            NcnnLoadDiagnosticCodec.decodeRelease(releaseWire().copyOf(NcnnLoadDiagnosticCodec.RELEASE_LONGS + 1))
        }
    }

    @Test
    fun fallbackCloseReleasesATaggedNonzeroHandleExactlyOnceAndRejectsLaterBorrowing() {
        val releaser = RecordingReleaser()
        val owner = owner(releaser)
        assertTrue(owner.isOpen)
        assertEquals(HANDLE, owner.withHandle { it })
        owner.close()
        owner.close()
        assertFalse(owner.isOpen)
        assertEquals(1, releaser.releases)
        assertEquals(0, releaser.reportedReleases)
        assertNull(owner.closeWithReport())
        illegalState { owner.withHandle { fail("Closed handle was loaned") } }
    }

    @Test
    fun reportedCloseDeletesOnceAndDoesNotRepeatTheReportOrFallbackRelease() {
        val releaser = RecordingReleaser()
        val owner = owner(releaser)
        val report = requireNotNull(owner.closeWithReport())
        assertEquals(NcnnLoadStage.AFTER_DELETE, report.snapshots.last().stage)
        assertFalse(owner.isOpen)
        assertNull(owner.closeWithReport())
        owner.close()
        assertEquals(1, releaser.reportedReleases)
        assertEquals(0, releaser.releases)
    }

    @Test
    fun detachingTransfersTheTaggedHandleOnceAndLeavesReleaseToTheNewOwner() {
        val releaser = RecordingReleaser()
        val owner = owner(releaser)
        val transferred = owner.detachHandle()
        assertEquals(HANDLE, transferred)
        assertFalse(owner.isOpen)
        assertEquals(0, releaser.releases)
        assertEquals(0, releaser.reportedReleases)
        illegalState { owner.detachHandle() }
        illegalState { owner.withHandle { fail("Transferred handle was loaned") } }
        owner.close()
        assertNull(owner.closeWithReport())
        assertEquals(0, releaser.releases)
        assertEquals(0, releaser.reportedReleases)

        // A consuming wrapper now owns the original tagged value; the old owner cannot free it.
        val adopted = NcnnDiagnosticNet(transferred, owner.loadReport, releaser)
        assertEquals(HANDLE, adopted.withHandle { it })
        adopted.close()
        adopted.close()
        owner.close()
        assertEquals(1, releaser.releases)
        assertEquals(0, releaser.reportedReleases)
    }

    @Test
    fun closedAndFailedOwnersCannotTransferAHandle() {
        for (reported in listOf(false, true)) {
            val releaser = RecordingReleaser()
            val owner = owner(releaser)
            if (reported) owner.closeWithReport() else owner.close()
            illegalState { owner.detachHandle() }
            assertFalse(owner.isOpen)
            assertEquals(if (reported) 0 else 1, releaser.releases)
            assertEquals(if (reported) 1 else 0, releaser.reportedReleases)
        }
        val releaser = RecordingReleaser()
        val report = NcnnLoadDiagnosticCodec.decodeLoad(load(loaded = false), hasHandle = false)
        val failed = NcnnDiagnosticNet(0, report, releaser)
        illegalState { failed.detachHandle() }
        failed.close()
        assertEquals(0, releaser.releases)
        assertEquals(0, releaser.reportedReleases)
    }

    @Test
    fun reentrantDetachCannotRemoveAHandleFromItsActiveLoan() {
        val releaser = RecordingReleaser()
        val owner = owner(releaser)
        try {
            owner.withHandle { handle ->
                illegalState { owner.detachHandle() }
                assertEquals(HANDLE, handle)
                assertTrue(owner.isOpen)
                assertEquals(0, releaser.releases)
                assertEquals(0, releaser.reportedReleases)
            }
            assertEquals(HANDLE, owner.withHandle { it })
        } finally {
            owner.close()
        }
        assertEquals(1, releaser.releases)
        assertEquals(0, releaser.reportedReleases)
    }

    @Test(timeout = 5_000)
    fun detachFromAnotherThreadWaitsUntilTheSynchronousHandleLoanEnds() {
        val entered = CountDownLatch(1)
        val finish = CountDownLatch(1)
        val detachStarted = CountDownLatch(1)
        val transferred = AtomicLong()
        val released = AtomicInteger()
        val failure = AtomicReference<Throwable?>()
        val releaser = object : NcnnDiagnosticReleaser {
            override fun release(handle: Long) {
                assertEquals(HANDLE, handle)
                released.incrementAndGet()
            }
            override fun releaseWithReport(handle: Long, output: LongArray) = fail("Unexpected report release")
        }
        val owner = owner(releaser)
        val borrower = thread {
            try {
                owner.withHandle {
                    entered.countDown()
                    assertTrue(finish.await(2, TimeUnit.SECONDS))
                    assertEquals(0, released.get())
                    assertEquals(0L, transferred.get())
                }
            } catch (error: Throwable) {
                failure.compareAndSet(null, error)
            }
        }
        assertTrue(entered.await(2, TimeUnit.SECONDS))
        val recipient = thread {
            try {
                detachStarted.countDown()
                transferred.set(owner.detachHandle())
            } catch (error: Throwable) {
                failure.compareAndSet(null, error)
            }
        }
        var detached = 0L
        try {
            assertTrue(detachStarted.await(2, TimeUnit.SECONDS))
            val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(1)
            while (recipient.isAlive && recipient.state != Thread.State.BLOCKED && System.nanoTime() < deadline) {
                Thread.yield()
            }
            assertEquals(Thread.State.BLOCKED, recipient.state)
            assertEquals(0L, transferred.get())
            assertEquals(0, released.get())
        } finally {
            finish.countDown()
            borrower.join(2_000)
            recipient.join(2_000)
            detached = transferred.getAndSet(0L)
            if (detached != 0L) releaser.release(detached)
            owner.close()
        }
        assertFalse(borrower.isAlive)
        assertFalse(recipient.isAlive)
        failure.get()?.let { throw it }
        assertEquals(HANDLE, detached)
        assertEquals(1, released.get())
        assertFalse(owner.isOpen)
    }

    @Test
    fun failedOutputCopyAndCorruptReleaseReportCannotCauseADoubleDelete() {
        val expected = OutOfMemoryError("synthetic copy failure after delete")
        for (fatal in listOf(false, true)) {
            val releaser = object : RecordingReleaser() {
                override fun releaseWithReport(handle: Long, output: LongArray) {
                    super.releaseWithReport(handle, output)
                    if (fatal) throw expected
                    output[0] = 0
                }
            }
            val owner = owner(releaser)
            if (fatal) {
                try {
                    owner.closeWithReport()
                    fail("Fatal copy failure was swallowed")
                } catch (actual: OutOfMemoryError) {
                    assertSame(expected, actual)
                }
            } else {
                rejects { owner.closeWithReport() }
            }
            assertFalse(owner.isOpen)
            owner.close()
            assertNull(owner.closeWithReport())
            assertEquals(1, releaser.reportedReleases)
            assertEquals(0, releaser.releases)
        }
    }

    @Test
    fun missingDiagnosticReleaseSymbolFallsBackOnceAndPreservesTheLinkageFailure() {
        val missing = UnsatisfiedLinkError("synthetic absent JNI entry before ownership transfer")
        var reportedAttempts = 0
        val releaser = object : RecordingReleaser() {
            override fun releaseWithReport(handle: Long, output: LongArray) {
                assertEquals(HANDLE, handle)
                reportedAttempts++
                throw missing
            }
        }
        val owner = owner(releaser)
        try {
            owner.closeWithReport()
            fail("Missing diagnostic entry was swallowed")
        } catch (actual: UnsatisfiedLinkError) {
            assertSame(missing, actual)
        }
        assertFalse(owner.isOpen)
        owner.close()
        assertNull(owner.closeWithReport())
        assertEquals(1, reportedAttempts)
        assertEquals(1, releaser.releases)
        assertEquals(0, releaser.reportedReleases)
    }

    @Test
    fun missingDiagnosticAndOrdinaryReleaseKeepBothFailuresWithoutRepeatingTeardown() {
        val missing = UnsatisfiedLinkError("synthetic absent diagnostic JNI entry")
        val unavailableRelease = UnsatisfiedLinkError("synthetic absent ordinary JNI entry")
        var attempts = 0
        val owner = owner(object : RecordingReleaser() {
            override fun releaseWithReport(handle: Long, output: LongArray) = throw missing
            override fun release(handle: Long) {
                assertEquals(HANDLE, handle)
                attempts++
                throw unavailableRelease
            }
        })
        try {
            owner.closeWithReport()
            fail("Both missing entries were swallowed")
        } catch (actual: UnsatisfiedLinkError) {
            assertSame(missing, actual)
            assertEquals(listOf(unavailableRelease), actual.suppressed.toList())
        }
        assertFalse(owner.isOpen)
        owner.close()
        assertNull(owner.closeWithReport())
        assertEquals(1, attempts)
    }

    @Test
    fun reentrantCloseOrBorrowCannotFreeAHandleInsideItsLoanAndFatalErrorsPropagate() {
        val releaser = RecordingReleaser()
        val owner = owner(releaser)
        val expected = AssertionError("synthetic borrowed failure")
        try {
            owner.withHandle<Unit> {
                illegalState { owner.close() }
                illegalState { owner.closeWithReport() }
                illegalState { owner.withHandle { fail("Nested loan") } }
                assertTrue(owner.isOpen)
                assertEquals(0, releaser.releases)
                throw expected
            }
            fail("Borrow failure was swallowed")
        } catch (actual: AssertionError) {
            assertSame(expected, actual)
        } finally {
            owner.close()
        }
        assertEquals(1, releaser.releases)
    }

    @Test(timeout = 5_000)
    fun closeFromAnotherThreadWaitsUntilTheSynchronousHandleLoanEnds() {
        val entered = CountDownLatch(1)
        val finish = CountDownLatch(1)
        val closeStarted = CountDownLatch(1)
        val released = AtomicInteger()
        val failure = AtomicReference<Throwable?>()
        val releaser = object : NcnnDiagnosticReleaser {
            override fun release(handle: Long) {
                assertEquals(HANDLE, handle)
                released.incrementAndGet()
            }
            override fun releaseWithReport(handle: Long, output: LongArray) = fail("Unexpected report release")
        }
        val owner = owner(releaser)
        val borrower = thread {
            try {
                owner.withHandle {
                    entered.countDown()
                    assertTrue(finish.await(2, TimeUnit.SECONDS))
                    assertEquals(0, released.get())
                }
            } catch (error: Throwable) {
                failure.compareAndSet(null, error)
            }
        }
        assertTrue(entered.await(2, TimeUnit.SECONDS))
        val closer = thread {
            try {
                closeStarted.countDown()
                owner.close()
            } catch (error: Throwable) {
                failure.compareAndSet(null, error)
            }
        }
        try {
            assertTrue(closeStarted.await(2, TimeUnit.SECONDS))
            val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(1)
            while (closer.isAlive && closer.state != Thread.State.BLOCKED && System.nanoTime() < deadline) {
                Thread.yield()
            }
            assertEquals(Thread.State.BLOCKED, closer.state)
            assertEquals(0, released.get())
        } finally {
            finish.countDown()
            borrower.join(2_000)
            closer.join(2_000)
            owner.close()
        }
        assertFalse(borrower.isAlive)
        assertFalse(closer.isAlive)
        failure.get()?.let { throw it }
        assertEquals(1, released.get())
        assertFalse(owner.isOpen)
    }

    @Test
    fun failedCreationOwnerHasNoHandleAndRequiresNoRelease() {
        val releaser = RecordingReleaser()
        val report = NcnnLoadDiagnosticCodec.decodeLoad(load(loaded = false), hasHandle = false)
        val owner = NcnnDiagnosticNet(0, report, releaser)
        assertFalse(owner.isOpen)
        illegalState { owner.withHandle { fail("Failed load had a handle") } }
        assertNull(owner.closeWithReport())
        owner.close()
        assertEquals(0, releaser.releases)
        assertEquals(0, releaser.reportedReleases)
    }

    private open class RecordingReleaser : NcnnDiagnosticReleaser {
        var releases = 0
        var reportedReleases = 0
        override fun release(handle: Long) {
            assertEquals(HANDLE, handle)
            releases++
        }
        override fun releaseWithReport(handle: Long, output: LongArray) {
            assertEquals(HANDLE, handle)
            reportedReleases++
            releaseWire().copyInto(output)
        }
    }

    private fun owner(releaser: NcnnDiagnosticReleaser) = NcnnDiagnosticNet(
        HANDLE,
        NcnnLoadDiagnosticCodec.decodeLoad(load(), hasHandle = true),
        releaser,
    )

    companion object {
        // Tagged arm64 pointers may appear negative as signed jlongs; only zero means no owner.
        private const val HANDLE = Long.MIN_VALUE + 123

        private fun versions(raw: LongArray) {
            raw[0] = 1
            raw[1] = 20261002
            raw[2] = 20261003
        }

        private fun options(raw: LongArray, start: Int) {
            raw[start] = 2
            raw[start + 1] = 20
            for (index in 2 until NcnnLoadDiagnosticCodec.OPTION_LONGS) {
                raw[start + index] = if (index % 2 == 0) 1 else 0
            }
        }

        private fun sample(raw: LongArray, start: Int, stage: NcnnLoadStage, index: Int) {
            raw[start] = stage.wireId.toLong()
            raw[start + 1] = 100L + index * 100
            raw[start + 2] = 110L + index * 100
            raw[start + 3] = 1000
            raw[start + 4] = 2000
            raw[start + 5] = 3000
            raw[start + 6] = 4000
            if (stage != NcnnLoadStage.BEFORE_NEW_NET && stage != NcnnLoadStage.AFTER_FAILED_DELETE &&
                stage != NcnnLoadStage.AFTER_DELETE
            ) {
                raw[start + 7] = 1
                options(raw, start + 8)
            }
        }

        private fun load(loaded: Boolean = true, paramFailed: Boolean = false): LongArray =
            LongArray(NcnnLoadDiagnosticCodec.LOAD_LONGS).also { raw ->
                versions(raw)
                raw[3] = when {
                    loaded -> 0
                    paramFailed -> -1
                    else -> 0
                }
                raw[4] = when {
                    loaded -> 0
                    paramFailed -> NcnnLoadReport.MODEL_RESULT_SKIPPED.toLong()
                    else -> -1
                }
                val stages = buildList {
                    add(NcnnLoadStage.BEFORE_NEW_NET)
                    add(NcnnLoadStage.AFTER_NEW_NET)
                    add(NcnnLoadStage.AFTER_CONFIG)
                    add(NcnnLoadStage.AFTER_LOAD_PARAM)
                    if (!paramFailed) add(NcnnLoadStage.AFTER_LOAD_MODEL)
                    if (!loaded) add(NcnnLoadStage.AFTER_FAILED_DELETE)
                }
                raw[5] = stages.size.toLong()
                raw[6] = if (loaded) 1 else 0
                stages.forEachIndexed { index, stage ->
                    sample(
                        raw,
                        NcnnLoadDiagnosticCodec.LOAD_HEADER_LONGS + index * NcnnLoadDiagnosticCodec.SAMPLE_LONGS,
                        stage,
                        index,
                    )
                }
            }

        private fun releaseWire(): LongArray = LongArray(NcnnLoadDiagnosticCodec.RELEASE_LONGS).also { raw ->
            versions(raw)
            raw[3] = 2
            sample(raw, NcnnLoadDiagnosticCodec.RELEASE_HEADER_LONGS, NcnnLoadStage.BEFORE_DELETE, 0)
            sample(
                raw,
                NcnnLoadDiagnosticCodec.RELEASE_HEADER_LONGS + NcnnLoadDiagnosticCodec.SAMPLE_LONGS,
                NcnnLoadStage.AFTER_DELETE,
                1,
            )
        }

        private fun rejects(block: () -> Unit) {
            try {
                block()
                fail("Malformed diagnostic accepted")
            } catch (_: IllegalArgumentException) {
                // Expected wire rejection.
            }
        }

        private fun illegalState(block: () -> Unit) {
            try {
                block()
                fail("Invalid handle lifetime accepted")
            } catch (_: IllegalStateException) {
                // Expected owner-state rejection.
            }
        }
    }
}
