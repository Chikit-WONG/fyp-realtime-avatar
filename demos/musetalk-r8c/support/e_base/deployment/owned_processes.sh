#!/bin/bash
# Linux Bash only. Source in the batch shell; never signal its inherited group.
# /proc start ticks prevent a stale/reused PID from becoming a cleanup target.
owned_stat() {
 local line tail
 [[ "$1" =~ ^[1-9][0-9]*$ && -O "/proc/$1" ]] || return 1
 IFS= read -r line 2>/dev/null < "/proc/$1/stat" || return 1
 tail=${line##*) }
 read -r -a OWNED_STAT <<< "$tail"
 [ "${#OWNED_STAT[@]}" -ge 20 ]
}

owned_same() {
 owned_stat "$1" && [ "${OWNED_STAT[19]}" = "$2" ] &&
 [ "${OWNED_STAT[3]}" = "$3" ] && [ "${OWNED_STAT[0]}" != Z ]
}

owned_group() {
 owned_same "$1" "${OWNED_START[$1]}" "$1" &&
 [ "${OWNED_STAT[1]}" = "$OWNED_PARENT" ] && [ "${OWNED_STAT[2]}" = "$1" ]
}

owned_processes_init() {
 command -v setsid >/dev/null || { echo 'setsid is required' >&2; return 1; }
 [ -r /proc/self/stat ] || return 1
 [[ "$1" =~ ^[1-9][0-9]*$ ]] && [ "$1" -le 15 ] || return 1
 # A background child must inherit our PGID, so setsid does not fork again.
 set +m
 OWNED_PARENT=$BASHPID
 OWNED_GRACE=$1
 declare -g -a OWNED_PIDS=() OWNED_STAT=()
 declare -g -A OWNED_START=()
 trap 'owned_exit_cleanup "$?"' EXIT
 trap 'exit 130' INT
 trap 'exit 143' TERM
}

owned_start() {
 local attempt
 setsid -- "$@" &
 OWNED_LAST_PID=$!
 OWNED_PIDS+=("$OWNED_LAST_PID")
 # Wait for setsid's exec, bounded to two seconds. No command/env is inspected.
 for ((attempt=0; attempt<200; attempt++)); do
  if owned_stat "$OWNED_LAST_PID"; then
   if [ "${OWNED_STAT[1]}" = "$OWNED_PARENT" ] &&
      [ "${OWNED_STAT[2]}" = "$OWNED_LAST_PID" ] &&
      [ "${OWNED_STAT[3]}" = "$OWNED_LAST_PID" ]; then
    OWNED_START[$OWNED_LAST_PID]=${OWNED_STAT[19]}
    return 0
   fi
  else
   echo "Owned service exited before registration: $OWNED_LAST_PID" >&2
   return 1
  fi
  sleep 0.01
 done
 echo "Could not verify isolated service session: $OWNED_LAST_PID" >&2
 return 1
}

owned_cleanup() {
 local pid entry sid deadline active group
 local -A groups=() starts=() sessions=() pgids=()
 # Snapshot members while each leader still proves ownership. After TERM the
 # leader may exit before a worker; retain each worker's exact start identity.
 for pid in "${OWNED_PIDS[@]}"; do
  if [[ -v OWNED_START[$pid] ]] && owned_group "$pid"; then
   groups[$pid]=${OWNED_START[$pid]}
  fi
 done
 for entry in /proc/[0-9]*/stat; do
  pid=${entry#/proc/}; pid=${pid%/stat}
  owned_stat "$pid" || continue
  sid=${OWNED_STAT[3]}
  if [[ -v groups[$sid] ]] && [ "${OWNED_STAT[19]}" -ge "${groups[$sid]}" ]; then
   starts[$pid]=${OWNED_STAT[19]}; sessions[$pid]=$sid; pgids[$pid]=${OWNED_STAT[2]}
  fi
 done
 for group in "${!groups[@]}"; do
  if owned_group "$group"; then kill -TERM -- "-$group" 2>/dev/null || true; fi
 done
 # A worker may have made another process group inside our owned session.
 for pid in "${!starts[@]}"; do
  if [ "${pgids[$pid]}" != "${sessions[$pid]}" ] && owned_same "$pid" "${starts[$pid]}" "${sessions[$pid]}"; then
   kill -TERM -- "$pid" 2>/dev/null || true
  fi
 done
 deadline=$((SECONDS+OWNED_GRACE))
 while [ "$SECONDS" -lt "$deadline" ]; do
  active=0
  for pid in "${!starts[@]}"; do
   if owned_same "$pid" "${starts[$pid]}" "${sessions[$pid]}"; then active=1; break; fi
  done
  [ "$active" -eq 1 ] || break
  sleep 0.1
 done
 # Re-verify every identity immediately before signaling. Never kill 0, a
 # caller/SSH group, a name match, or an unverified/reused PID.
 for group in "${!groups[@]}"; do
  if owned_group "$group"; then kill -KILL -- "-$group" 2>/dev/null || true; fi
 done
 for pid in "${!starts[@]}"; do
  if owned_same "$pid" "${starts[$pid]}" "${sessions[$pid]}"; then
   kill -KILL -- "$pid" 2>/dev/null || true
  fi
 done
 # KILL can still leave an uninterruptible kernel task. Never block in wait
 # on a live child: return to Slurm's allocation/cgroup cleanup after 2 s.
 deadline=$((SECONDS+2))
 while [ "$SECONDS" -lt "$deadline" ]; do
  active=0
  for pid in "${OWNED_PIDS[@]}"; do
   if [[ -v OWNED_START[$pid] ]] && owned_same "$pid" "${OWNED_START[$pid]}" "$pid"; then active=1; break; fi
  done
  [ "$active" -eq 1 ] || break
  sleep 0.1
 done
 for pid in "${OWNED_PIDS[@]}"; do
  if [[ -v OWNED_START[$pid] ]] && owned_same "$pid" "${OWNED_START[$pid]}" "$pid"; then
   echo "Owned process still live after bounded cleanup; Slurm must reap it: $pid" >&2
  else
   # A child whose /proc entry is gone/zombie cannot make wait unbounded.
   if ! owned_stat "$pid" || [ "${OWNED_STAT[0]}" = Z ]; then wait "$pid" 2>/dev/null || true; fi
  fi
 done
}

owned_exit_cleanup() {
 local status=$1
 trap - EXIT
 trap '' INT TERM
 owned_cleanup || echo 'Owned process cleanup encountered an error; Slurm must reap remaining tasks.' >&2
 exit "$status"
}
