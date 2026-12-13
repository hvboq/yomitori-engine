package li.joye.yakuyomi.engine

import android.os.ParcelFileDescriptor
import android.system.ErrnoException
import android.system.Os
import android.system.OsConstants
import android.util.Log
import java.io.Closeable
import java.io.File
import java.io.FileNotFoundException
import java.io.IOException

/** Coordinates publication, directory lookups and opening model files within this process. */
object ModelFileAccess {
    private val names = Any()

    internal class PinnedDescriptor(val path: String, private val resource: Closeable) : Closeable {
        override fun close() = resource.close()
    }

    fun <T> withStableNames(block: () -> T): T = synchronized(names, block)

    internal fun holdsStableNamesLock(): Boolean = Thread.holdsLock(names)

    internal fun <T> withPinnedPair(
        selectParam: () -> String,
        binPath: String,
        load: (String, String) -> T,
    ): T = withPinnedPair(selectParam, binPath, ::openReadOnly, load)

    internal fun <T> withPinnedPair(
        selectParam: () -> String,
        binPath: String,
        open: (File) -> PinnedDescriptor,
        load: (String, String) -> T,
    ): T {
        var param: PinnedDescriptor? = null
        var bin: PinnedDescriptor? = null
        try {
            val paths = synchronized(names) {
                val selected = selectParam()
                try {
                    param = open(File(selected))
                    bin = open(File(binPath))
                    checkNotNull(param).path to checkNotNull(bin).path
                } catch (_: FileNotFoundException) {
                    // An empty POSIX path always fails at the corresponding native load stage.
                    // Keep the selected inode pinned even if the writer publishes during load.
                    param?.path.orEmpty() to ""
                }
            }
            // A later rename or unlink cannot change the inodes behind these descriptors.
            return load(paths.first, paths.second)
        } finally {
            closePin(bin)
            closePin(param)
        }
    }

    private fun openReadOnly(file: File): PinnedDescriptor {
        val rawFd = try {
            Os.open(
                file.path,
                OsConstants.O_RDONLY or OsConstants.O_CLOEXEC or OsConstants.O_NOFOLLOW,
                0,
            )
        } catch (error: ErrnoException) {
            throw FileNotFoundException(file.path).apply { initCause(error) }
        }
        val descriptor = try {
            val mode = Os.fstat(rawFd).st_mode
            if (!OsConstants.S_ISREG(mode)) {
                throw FileNotFoundException("Not a regular file: ${file.path}")
            }
            ParcelFileDescriptor.dup(rawFd)
        } catch (error: ErrnoException) {
            throw FileNotFoundException(file.path).apply { initCause(error) }
        } finally {
            try {
                Os.close(rawFd)
            } catch (_: ErrnoException) {
            }
        }
        return try {
            PinnedDescriptor("/proc/self/fd/${descriptor.fd}", descriptor)
        } catch (error: Throwable) {
            closePin(descriptor)
            throw error
        }
    }

    private fun closePin(pin: Closeable?) {
        try {
            pin?.close()
        } catch (error: IOException) {
            // The caller still owns any native handle that was returned successfully.
            Log.w("ModelFileAccess", "Failed to close a model descriptor", error)
        }
    }
}
