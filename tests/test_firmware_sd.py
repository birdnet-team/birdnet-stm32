"""The firmware's SD card driver, compiled for the host against a card that stops answering."""

import shutil
import subprocess
from pathlib import Path

import pytest

FIRMWARE = Path(__file__).resolve().parents[1] / "firmware"

HAL = """
#pragma once
#include <stdint.h>
typedef struct { int unused; } SD_HandleTypeDef;
typedef struct { uint32_t LogBlockNbr, LogBlockSize; } HAL_SD_CardInfoTypeDef;
typedef enum { HAL_OK, HAL_ERROR } HAL_StatusTypeDef;
typedef enum { HAL_SD_CARD_TRANSFER = 4, HAL_SD_CARD_SENDING = 5, HAL_SD_CARD_ERROR = 0 } HAL_SD_CardStateTypeDef;
HAL_StatusTypeDef HAL_SD_ReadBlocks(SD_HandleTypeDef *, uint8_t *, uint32_t, uint32_t, uint32_t);
HAL_StatusTypeDef HAL_SD_WriteBlocks(SD_HandleTypeDef *, const uint8_t *, uint32_t, uint32_t, uint32_t);
HAL_SD_CardStateTypeDef HAL_SD_GetCardState(SD_HandleTypeDef *);
void HAL_SD_GetCardInfo(SD_HandleTypeDef *, HAL_SD_CardInfoTypeDef *);
uint32_t HAL_GetTick(void);
"""
MAIN = """
#include <stdio.h>
#include <stdlib.h>
#include "sd_diskio.h"
SD_HandleTypeDef hsd_sdmmc[1];
static uint32_t now, ready_at;
uint32_t HAL_GetTick(void) { return now; }
HAL_SD_CardStateTypeDef HAL_SD_GetCardState(SD_HandleTypeDef *h) {
    (void)h; now++;  /* a status request takes 1 ms */
    return now - ready_at < 0x80000000u ? HAL_SD_CARD_TRANSFER : HAL_SD_CARD_ERROR;
}
HAL_StatusTypeDef HAL_SD_ReadBlocks(SD_HandleTypeDef *h, uint8_t *b, uint32_t s, uint32_t n, uint32_t t) {
    (void)h; (void)b; (void)s; (void)n; (void)t; return HAL_OK;
}
HAL_StatusTypeDef HAL_SD_WriteBlocks(SD_HandleTypeDef *h, const uint8_t *b, uint32_t s, uint32_t n, uint32_t t) {
    (void)h; (void)b; (void)s; (void)n; (void)t; return HAL_OK;
}
void HAL_SD_GetCardInfo(SD_HandleTypeDef *h, HAL_SD_CardInfoTypeDef *i) { (void)h; i->LogBlockNbr = i->LogBlockSize = 0; }
int main(int argc, char **argv) {
    (void)argc;
    uint32_t start = now = (uint32_t)strtoul(argv[1], NULL, 10);
    uint8_t block[512];
    ready_at = start + (uint32_t)strtoul(argv[2], NULL, 10);
    DRESULT read = SD_Driver.disk_read(0, block, 0, 1);
    uint32_t waited = now - start;
    ready_at = now + (uint32_t)strtoul(argv[2], NULL, 10);
    printf("%d %d %lu\\n", read == RES_OK, SD_Driver.disk_write(0, block, 0, 1) == RES_OK, (unsigned long)waited);
    return 0;
}
"""


@pytest.fixture(scope="module")
def transfer(tmp_path_factory):
    compiler = shutil.which("gcc") or shutil.which("cc")
    if compiler is None:
        pytest.skip("no native C compiler")
    build = tmp_path_factory.mktemp("sd")
    (build / "stm32n6xx_hal.h").write_text(HAL)
    (build / "main.c").write_text(MAIN)
    includes = [f"-I{d}" for d in (build, FIRMWARE / "Config", FIRMWARE / "Drivers" / "FatFs")]
    sources = [str(build / "main.c"), str(FIRMWARE / "Drivers" / "FatFs" / "sd_diskio.c")]
    subprocess.run([compiler, "-Wall", *includes, "-o", str(build / "sd"), *sources], check=True)

    def transfer(clock, ready_after):
        args = [str(build / "sd"), str(clock), str(ready_after)]
        run = subprocess.run(args, capture_output=True, text=True, timeout=20, check=True)
        return tuple(map(int, run.stdout.split()))

    return transfer


@pytest.mark.parametrize("clock", [0, 2**32 - 100], ids=["start", "tick-overflow"])
def test_a_card_that_does_not_get_ready_fails_the_transfer(transfer, clock):
    assert transfer(clock, 300) == (1, 1, 300)
    read, write, waited = transfer(clock, 10**8)
    assert (read, write) == (0, 0) and 1000 <= waited <= 1001
