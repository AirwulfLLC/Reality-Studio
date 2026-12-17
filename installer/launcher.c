// The Mac app's program: starts Studio with the app's own Python. Its output goes to ~/.aertak/studio.log.
#include <fcntl.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

int main(int argc, char **argv) {
    char raw[PATH_MAX], exe[PATH_MAX], python[PATH_MAX], path[PATH_MAX];
    uint32_t size = sizeof raw;
    if (_NSGetExecutablePath(raw, &size) != 0 || !realpath(raw, exe)) return 1;
    for (int i = 0; i < 2; i++) *strrchr(exe, '/') = 0;  // .../Contents
    if (snprintf(python, sizeof python, "%s/Resources/app/runtime/python/bin/python3", exe) >= (int)sizeof python) return 1;
    const char *home = getenv("AERTAK_HOME");
    if (home) snprintf(path, sizeof path, "%s", home);
    else snprintf(path, sizeof path, "%s/.aertak", getenv("HOME") ? getenv("HOME") : "/tmp");
    mkdir(path, 0755);
    if (chdir(path) == 0) {
        int log = open("studio.log", O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (log >= 0) { dup2(log, 1); dup2(log, 2); }
    }
    unsetenv("PYTHONHOME");
    unsetenv("PYTHONPATH");
    setenv("PYTHONUTF8", "1", 1);
    setenv("PYTHONNOUSERSITE", "1", 1);
    setenv("PYTHONDONTWRITEBYTECODE", "1", 1);  // The signed app must not change.
    char **args = calloc(argc + 5, sizeof *args);
    int n = 0;
    args[n++] = python; args[n++] = "-u"; args[n++] = "-m"; args[n++] = "aertak.studio";
    for (int i = 1; i < argc; i++)
        if (strncmp(argv[i], "-psn", 4) != 0) args[n++] = argv[i];
    execv(python, args);
    perror(python);
    return 1;
}
