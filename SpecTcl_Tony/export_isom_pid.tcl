# Export the two ARIS PID spectra from each event file in runs_isom.clu.
# In an idle SpecTcl console with the experiment definitions loaded:
#   source ./export_isom_pid.tcl
#   export_isom_pid
# Optional arguments: export_isom_pid /path/to/runs.clu /path/to/output
# Each ASCII .spc contains Z vs AoQ first and Q vs AoQ second.

namespace eval ::isomPid {
    variable scriptDir [file dirname [file normalize [info script]]]
    variable pidSpectra {arisPID.Z._vs_AoQ arisPID.Q.:.AoQ}
    variable busy
    if {![info exists busy]} {set busy 0}
}

proc ::isomPid::readList {listFile} {
    set f [open $listFile r]
    try {
        fconfigure $f -encoding utf-8
        set lines [split [string trimleft [read $f] \ufeff] \n]
    } finally {
        close $f
    }
    set jobs {}
    foreach line $lines {
        set entry [string trim $line]
        if {$entry eq "" || [string index $entry 0] eq "#"} {continue}
        set eventFile [file normalize [file join [file dirname $listFile] $entry]]
        set stem [file rootname [file tail $eventFile]]
        if {[dict exists $jobs $stem]} {error "Duplicate output name in $listFile: $stem"}
        dict set jobs $stem $eventFile
    }
    if {![dict size $jobs]} {error "No event files in $listFile"}
    return $jobs
}

proc ::isomPid::onOnlineState {args} {
    # SpecTcl 5.13 writes Halted on END_RUN while RunState is still 1.
    # At file EOF it calls stop, then writes Halted again from OnEndFile.
    if {!$::RunState && $::OnlineState eq "Halted"} {set ::isomPid::sawEof 1}
}

proc ::isomPid::replay {eventFile spectra} {
    variable sawEof
    if {![file isfile $eventFile] || ![file readable $eventFile]} {
        error "Cannot read event file: $eventFile"
    }
    ::attach -format ring -file $eventFile
    ::clear {*}$spectra
    set sawEof 0
    trace add variable ::OnlineState write ::isomPid::onOnlineState
    try {
        ::start
        # Native file handlers also run the experiment's Tcl calibration callbacks.
        while {$::RunState} {uplevel #0 {vwait ::RunState}}
        if {!$sawEof} {error "Replay stopped before EOF: $eventFile"}
    } finally {
        trace remove variable ::OnlineState write ::isomPid::onOnlineState
    }
}

# SpecTcl ends 1D ASCII records with "(-1) -1" and 2D records with "(-1 -1) -1".
proc ::isomPid::complete {path spectra} {
    if {![file isfile $path]} {return 0}
    set f [open $path r]
    try {
        set records 0
        set endMarker ""
        while {[gets $f line] >= 0} {
            if {$line eq ""} {continue}
            if {$endMarker eq ""} {
                if {![regexp {^"([^"]+)"\s+\((\d+(?:\s+\d+)?)\)\s*$} $line -> name bins]
                    || $records >= [llength $spectra] || $name ne [lindex $spectra $records]} {return 0}
                set endMarker "([join [lrepeat [llength $bins] -1] { }]) -1"
            } elseif {$line eq $endMarker} {
                incr records
                set endMarker ""
            } elseif {[string index $line 0] eq "\""} {
                return 0
            }
        }
        return [expr {$endMarker eq "" && $records == [llength $spectra]}]
    } finally {
        close $f
    }
}

proc ::isomPid::save {path spectra} {
    set f [file tempfile temporary [file join [file dirname $path] .isom-pid.tmp]]
    try {
        try {
            ::swrite -format ascii $f {*}$spectra
        } finally {
            close $f
        }
        if {![complete $temporary $spectra]} {error "Incomplete spectrum export for $path"}
        file rename -- $temporary $path
    } finally {
        if {[file exists $temporary]} {file delete -- $temporary}
    }
}

proc ::isomPid::exportRuns {listFile outputDir groups {requiredGates {}}} {
    variable scriptDir
    variable busy
    if {$busy} {error "A run export is already in progress"}
    if {![info exists ::RunState] || ![info exists ::OnlineState]} {
        error "Run this command in the experiment's SpecTcl console"
    }
    if {$::RunState} {error "The analyzer is active. Start the export in an idle SpecTcl session."}
    set spectra [concat {*}[dict values $groups]]
    foreach name $spectra {
        set entry [lindex [::spectrum -list -showgate $name] 0]
        if {[lindex $entry 1] ne $name} {
            error "Missing spectrum: $name. Load the experiment definitions first."
        }
        if {[dict exists $requiredGates $name]} {
            set gate [dict get $requiredGates $name]
            if {[lindex $entry end] ne $gate} {
                error "$name has gate '[lindex $entry end]'; expected '$gate'. Check the loaded definitions."
            }
        }
    }
    if {$listFile eq ""} {set listFile [file join $scriptDir runs_isom.clu]}
    set listFile [file normalize $listFile]
    if {$outputDir eq ""} {set outputDir [file join [file dirname $listFile] pid_by_run]}
    set outputDir [file normalize $outputDir]
    set jobs [readList $listFile]
    set f [open [file join $scriptDir isom_skip_runs.txt] r]
    try {set excluded [read $f]} finally {close $f}
    file mkdir $outputDir
    set busy 1
    try {
        set replayed 0
        set skipped 0
        dict for {stem eventFile} $jobs {
            if {[regexp {^run-([0-9]+)(?:-|$)} $stem -> digits] && [scan $digits %d] in $excluded} {
                puts "Skipping excluded run: $stem"
                incr skipped
                continue
            }
            set pending {}
            dict for {suffix names} $groups {
                set output [file join $outputDir "${stem}_${suffix}.spc"]
                if {![file exists $output]} {
                    dict set pending $output $names
                } elseif {![complete $output $names]} {
                    error "Existing output is incomplete or different: $output. Use another output directory or move it aside."
                }
            }
            if {![dict size $pending]} {
                puts "Already exported $stem"
                incr skipped
                continue
            }
            puts "Replaying $eventFile"
            replay $eventFile $spectra
            dict for {output names} $pending {
                save $output $names
                puts "Saved $output"
            }
            incr replayed
        }
        return "Replayed $replayed, skipped $skipped of [dict size $jobs] in $outputDir"
    } finally {
        set busy 0
    }
}

proc ::export_isom_pid {{listFile ""} {outputDir ""}} {
    set groups [dict create pid $::isomPid::pidSpectra]
    return [::isomPid::exportRuns $listFile $outputDir $groups]
}
