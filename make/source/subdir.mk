# Add inputs and outputs from these tool invocations to the build variables 
C_SRCS += \
../source/bdd.c \
../source/bridge.c \
../source/cold_standby.c \
../source/hot_standby.c \
../source/integral.c \
../source/koon.c \
../source/load_sharing.c \
../source/pand.c \
../source/parallel.c \
../source/pdep.c \
../source/reliability.c \
../source/seq.c \
../source/series.c \
../source/warm_standby.c 

C_DEPS += \
./source/bdd.d \
./source/bridge.d \
./source/cold_standby.d \
./source/hot_standby.d \
./source/integral.d \
./source/koon.d \
./source/load_sharing.d \
./source/pand.d \
./source/parallel.d \
./source/pdep.d \
./source/reliability.d \
./source/seq.d \
./source/series.d \
./source/warm_standby.d 

OBJS_AR += \
./source/bdd.ar.o \
./source/bridge.ar.o \
./source/cold_standby.ar.o \
./source/hot_standby.ar.o \
./source/integral.ar.o \
./source/koon.ar.o \
./source/load_sharing.ar.o \
./source/pand.ar.o \
./source/parallel.ar.o \
./source/pdep.ar.o \
./source/reliability.ar.o \
./source/seq.ar.o \
./source/series.ar.o \
./source/warm_standby.ar.o 

OBJS_SO += \
./source/bdd.so.o \
./source/bridge.so.o \
./source/cold_standby.so.o \
./source/hot_standby.so.o \
./source/integral.so.o \
./source/koon.so.o \
./source/load_sharing.so.o \
./source/pand.so.o \
./source/parallel.so.o \
./source/pdep.so.o \
./source/reliability.so.o \
./source/seq.so.o \
./source/series.so.o \
./source/warm_standby.so.o 


# Each subdirectory must supply rules for building sources it contributes
source/%.ar.o: ../source/%.c source/subdir.mk
	@echo 'Building file: $<'
	@echo 'Invoking: C Compiler'
	$(CC) $(C_FLAGS) -O3 -Wall -c -fmessage-length=0 -MMD -MP -MF"$(@:%.ar.o=%.d)" -MT"$@" -o "$@" "$<"
	@echo 'Finished building: $<'
	@echo ' '

source/%.so.o: ../source/%.c source/subdir.mk
	@echo 'Building file: $<'
	@echo 'Invoking: C Compiler'
	$(CC) $(C_FLAGS) $(C_FLAGS_SHARED) -O3 -Wall -c -fmessage-length=0 -MMD -MP -MF"$(@:%.so.o=%.d)" -MT"$@" -o "$@" "$<"
	@echo 'Finished building: $<'
	@echo ' '

