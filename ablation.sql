-- Comparing percentiles query.
with dist_view as (
    select dr,
        array_cosine_distance(rag_embed_all.embed, summary_embed.embed) as dist_all,
        array_cosine_distance(rag_embed_text.embed, summary_embed.embed) as dist_text,
        array_cosine_distance(rag_embed_image.embed, summary_embed.embed) as dist_image
    from rag_embed_image
        join summary_embed using (dr)
        join rag_embed_all using (dr)
        join rag_embed_text using (dr)
)
select quantile_cont(dist_all, [0.25, 0.5, 0.75]) as dist_all_quantiles,
    quantile_cont(dist_image, [0.25, 0.5, 0.75]) as dist_image_quantiles,
    quantile_cont(dist_text, [0.25, 0.5, 0.75]) as dist_text_quantiles
from dist_view;
-- Comparing minimum distance count
with dist_view as (
    select dr,
        array_cosine_distance(rag_embed_all.embed, summary_embed.embed) as dist_all,
        array_cosine_distance(rag_embed_text.embed, summary_embed.embed) as dist_text,
        array_cosine_distance(rag_embed_image.embed, summary_embed.embed) as dist_image
    from rag_embed_image
        join summary_embed using (dr)
        join rag_embed_all using (dr)
        join rag_embed_text using (dr)
),
min_dist_view as (
    select *,
        least(dist_all, dist_text, dist_image) as least_dist
    from dist_view
),
min_dist_map as (
    select case
            when least_dist == dist_all then 'all'
            when least_dist == dist_text then 'text'
            when least_dist == dist_image then 'image'
            else 'invalid'
        end as dist_map,
        *
    from min_dist_view
)
select dist_map,
    count(*) as c
from min_dist_map
group by dist_map
order by c desc;