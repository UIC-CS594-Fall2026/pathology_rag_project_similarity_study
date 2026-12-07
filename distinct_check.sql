select *
from (
        select sha256(image ['bytes']),
            count(distinct image ['bytes']) as image_count
        from raw_data
        group by sha256(image ['bytes'])
    )
where image_count > 1;